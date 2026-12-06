"""Unit tests for hardware detection, HF GGUF grouping, fit planner, and installer selection."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from colab_heavy_llm.hardware import (
    HardwareSpec,
    parse_cuda_version,
    parse_lscpu_topology,
    parse_nvidia_smi_query,
)
from colab_heavy_llm.hf_models import DEFAULT_REPO_ID, extract_quant_name, group_gguf_files
from colab_heavy_llm.planner import (
    FitTier,
    LaunchConfig,
    build_launch_plan,
    recommend_best_variant,
    recommend_variants,
)
from colab_heavy_llm.storage import ConversationStore


def _make_hw(vram: float, ram_total: float, ram_avail: float, disk_free: float, gpu_name: str = "NVIDIA A100-SXM4-80GB") -> HardwareSpec:
    return HardwareSpec(
        gpu_name=gpu_name,
        gpu_vram_gb=vram,
        gpu_free_vram_gb=vram,
        gpu_count=1 if vram > 0 else 0,
        cuda_version="12.8" if vram > 0 else None,
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        cpu_cores=12,
        disk_path="/content",
        disk_total_gb=235.0,
        disk_free_gb=disk_free,
        is_colab=True,
        drive_mounted=True,
    )


class TestHardwareParsing(unittest.TestCase):
    def test_parse_nvidia_smi_single_a100_80gb(self) -> None:
        raw = "NVIDIA A100-SXM4-80GB, 81920, 81200\n"
        name, total, free, count = parse_nvidia_smi_query(raw)
        self.assertEqual(name, "NVIDIA A100-SXM4-80GB")
        self.assertEqual(total, 80.0)
        self.assertAlmostEqual(free, 79.3, places=1)
        self.assertEqual(count, 1)

    def test_parse_cuda_version(self) -> None:
        header = "| NVIDIA-SMI 560.35.03   Driver Version: 560.35.03   CUDA Version: 12.8 |"
        self.assertEqual(parse_cuda_version(header), "12.8")
        nvcc = "Cuda compilation tools, release 12.6, V12.6.85"
        self.assertEqual(parse_cuda_version(nvcc), "12.6")

    def test_profile_labels(self) -> None:
        hw80 = _make_hw(80.0, 167.1, 160.0, 195.0, "NVIDIA A100-SXM4-80GB")
        self.assertEqual(hw80.profile_label, "A100 80GB High-RAM")

        hw40 = _make_hw(40.0, 83.5, 80.0, 195.0, "NVIDIA A100-SXM4-40GB")
        self.assertEqual(hw40.profile_label, "A100 40GB")

    def test_parse_lscpu_colab_a100(self) -> None:
        lscpu_sample = (
            "CPU(s): 12\n"
            "Thread(s) per core: 2\n"
            "Core(s) per socket: 6\n"
            "Socket(s): 1\n"
            "Flags: avx2 avx512f avx512_vnni\n"
        )
        physical, has_vnni = parse_lscpu_topology(lscpu_sample)
        self.assertEqual(physical, 6)
        self.assertTrue(has_vnni)


class TestHFModelGrouping(unittest.TestCase):
    def test_extract_quant_name(self) -> None:
        self.assertEqual(
            extract_quant_name("UD-Q2_K_XL/DeepSeek-V4.1-Flash-UD-Q2_K_XL-00001-of-00004.gguf"),
            "UD-Q2_K_XL",
        )
        self.assertEqual(extract_quant_name("Qwen3.8-27B-Q4_K_M.gguf"), "Q4_K_M")
        self.assertEqual(extract_quant_name("model-IQ2_XXS-00001-of-00003.gguf"), "IQ2_XXS")

    def test_group_multi_shard_and_mmproj(self) -> None:
        gb = 1024**3
        entries = [
            ("UD-Q2_K_XL/DeepSeek-R1-UD-Q2_K_XL-00001-of-00003.gguf", 50 * gb),
            ("UD-Q2_K_XL/DeepSeek-R1-UD-Q2_K_XL-00002-of-00003.gguf", 50 * gb),
            ("UD-Q2_K_XL/DeepSeek-R1-UD-Q2_K_XL-00003-of-00003.gguf", 42 * gb),
            ("UD-IQ1_S/DeepSeek-R1-UD-IQ1_S-00001-of-00002.gguf", 60 * gb),
            ("UD-IQ1_S/DeepSeek-R1-UD-IQ1_S-00002-of-00002.gguf", 58 * gb),
            ("mmproj-BF16.gguf", 1 * gb),
            ("README.md", 1024),
        ]
        variants, mmproj = group_gguf_files("unsloth/DeepSeek-R1-0528-GGUF", entries)
        self.assertEqual(len(variants), 2)
        self.assertEqual(mmproj, ["mmproj-BF16.gguf"])

        top = variants[0]
        self.assertEqual(top.quant_name, "UD-Q2_K_XL")
        self.assertEqual(top.shard_count, 3)
        self.assertEqual(top.total_gb, 142.0)
        self.assertTrue(top.is_moe_hint)
        self.assertTrue(top.is_dynamic_quant)
        self.assertTrue(top.complete)
        self.assertEqual(top.primary_file, "UD-Q2_K_XL/DeepSeek-R1-UD-Q2_K_XL-00001-of-00003.gguf")


class TestLaunchPlanner(unittest.TestCase):
    def _variant(self, size_gb: float, quant: str = "UD-Q2_K_XL", repo: str = "unsloth/GLM-5.3-Flash-GGUF") -> object:
        entries = [(f"{quant}/model-{quant}.gguf", int(size_gb * (1024**3)))]
        variants, _ = group_gguf_files(repo, entries)
        return variants[0]

    def test_a100_80gb_high_ram_tiers(self) -> None:
        hw80 = _make_hw(80.0, 167.1, 160.0, 195.0)

        # Tier 1: VRAM Full (e.g. 27B Q8 = 29 GB)
        v_small = self._variant(29.0, "Q8_0", "unsloth/Qwen3.8-27B-GGUF")
        p_small = build_launch_plan(hw80, v_small)
        self.assertEqual(p_small.tier, FitTier.VRAM_FULL)
        self.assertTrue(p_small.can_launch)
        self.assertIn("--host", p_small.server_args)
        self.assertIn("127.0.0.1", p_small.server_args)
        self.assertIn("--jinja", p_small.server_args)

        # Tier 2: Hybrid VRAM + High-RAM (e.g. 165 GB MoE fits in 80 + 160 GB and 195 GB disk)
        v_big_moe = self._variant(165.0, "UD-Q2_K_XL", "unsloth/DeepSeek-V4.1-Flash-1017-GGUF")
        p_big = build_launch_plan(hw80, v_big_moe)
        self.assertEqual(p_big.tier, FitTier.HYBRID_RAM)
        self.assertTrue(p_big.can_launch)

        # Tier 4: Disk Exceeded (e.g. 220 GB > 187 GB usable disk)
        v_huge = self._variant(220.0, "Q4_K_M", "unsloth/DeepSeek-R1-0528-GGUF")
        p_huge = build_launch_plan(hw80, v_huge)
        self.assertEqual(p_huge.tier, FitTier.DISK_EXCEEDED)
        self.assertFalse(p_huge.can_launch)

    def test_a100_40gb_ssd_mmap_gate(self) -> None:
        hw40 = _make_hw(40.0, 83.5, 78.0, 195.0, "NVIDIA A100-SXM4-40GB")
        v_145 = self._variant(145.0, "UD-Q2_K_XL", "unsloth/DeepSeek-R1-0528-GGUF")

        # Blocked by default until user opts in to SSD mmap
        p_default = build_launch_plan(hw40, v_145, LaunchConfig(allow_ssd_mmap=False))
        self.assertEqual(p_default.tier, FitTier.SSD_MMAP)
        self.assertTrue(p_default.requires_mmap_opt_in)
        self.assertFalse(p_default.can_launch)

        # Allowed once opted in
        p_optin = build_launch_plan(hw40, v_145, LaunchConfig(allow_ssd_mmap=True))
        self.assertEqual(p_optin.tier, FitTier.SSD_MMAP)
        self.assertFalse(p_optin.requires_mmap_opt_in)
        self.assertTrue(p_optin.can_launch)
        self.assertIn("--cpu-moe", p_optin.server_args)

    def test_recommend_best_variant(self) -> None:
        hw40 = _make_hw(40.0, 83.5, 78.0, 195.0, "NVIDIA A100-SXM4-40GB")
        gb = 1024**3
        entries = [
            ("Q8_0/model-Q8_0.gguf", 240 * gb),         # Disk exceeded
            ("Q4_K_M/model-Q4_K_M.gguf", 140 * gb),     # SSD mmap
            ("UD-Q2_K_XL/model-UD-Q2_K_XL.gguf", 95 * gb),  # Hybrid RAM (should win!)
            ("UD-IQ1_S/model-UD-IQ1_S.gguf", 65 * gb),  # Hybrid RAM (lower quality)
        ]
        variants, _ = group_gguf_files("unsloth/GLM-5.3-Flash-GGUF", entries)
        rec = recommend_best_variant(hw40, variants)
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec[0].quant_name, "UD-Q2_K_XL")
        self.assertEqual(rec[1].tier, FitTier.HYBRID_RAM)

    def test_measured_a100_80gb_qwen38_flash_next_recommendations(self) -> None:
        # Exact measured Colab A100 80GB High-RAM environment
        hw_measured = HardwareSpec(
            gpu_name="NVIDIA A100-SXM4-80GB",
            gpu_vram_gb=79.25,
            gpu_free_vram_gb=78.83,
            gpu_count=1,
            cuda_version="13.0",
            compute_capability="8.0",
            ram_total_gb=167.05,
            ram_available_gb=163.98,
            cpu_cores=12,
            physical_cpu_cores=6,
            has_avx512_vnni=True,
            disk_path="/content",
            disk_total_gb=235.68,
            disk_free_gb=235.58,
            is_colab=True,
            drive_mounted=True,
        )
        self.assertEqual(DEFAULT_REPO_ID, "unsloth/Qwen3.8-Flash-Next-GGUF")

        gb = 1024**3
        entries = [
            # Auxiliary MTP / mmproj files must be excluded and never selected as the base model!
            ("MTP/mtp-Qwen3.8-Flash-Next-shared-BF16.gguf", 5 * gb),
            ("mtp-Qwen3.8-Flash-Next-BF16.gguf", 8 * gb),
            ("mmproj-BF16.gguf", 1 * gb),
            ("Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00004.gguf", 47 * gb),
            ("Q8_0/Qwen3.8-Flash-Next-Q8_0-00002-of-00004.gguf", 47 * gb),
            ("Q8_0/Qwen3.8-Flash-Next-Q8_0-00003-of-00004.gguf", 47 * gb),
            ("Q8_0/Qwen3.8-Flash-Next-Q8_0-00004-of-00004.gguf", 47 * gb),
            ("UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002.gguf", 48 * gb),
            ("UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00002.gguf", 47 * gb),
            ("UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00002.gguf", 36 * gb),
            ("UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00002.gguf", 36 * gb),
        ]
        variants, mmproj = group_gguf_files(DEFAULT_REPO_ID, entries)
        self.assertEqual(mmproj, ["mmproj-BF16.gguf"])
        self.assertEqual({v.quant_name for v in variants}, {"Q8_0", "UD-Q4_K_XL", "UD-Q2_K_XL"})
        recs = recommend_variants(hw_measured, variants)
        self.assertIsNotNone(recs["balanced"])
        self.assertIsNotNone(recs["max_quality"])
        assert recs["balanced"] is not None and recs["max_quality"] is not None

        # Balanced chooses UD-Q4_K_XL (~95 GB: MoE in VRAM, N-gram in RAM); Max Quality chooses Q8_0 (~188 GB)
        self.assertEqual(recs["balanced"][0].quant_name, "UD-Q4_K_XL")
        self.assertEqual(recs["balanced"][1].tier, FitTier.HYBRID_RAM)
        self.assertEqual(recs["max_quality"][0].quant_name, "Q8_0")
        self.assertEqual(recs["max_quality"][1].tier, FitTier.HYBRID_RAM)

        # Verify physical core decode threads (-t 6) and logical batch threads (-tb 12)
        args = recs["balanced"][1].server_args
        self.assertEqual(args[args.index("-t") + 1], "6")
        self.assertEqual(args[args.index("-tb") + 1], "12")
        self.assertGreater(recs["balanced"][1].estimated_dl_min_single, recs["balanced"][1].estimated_dl_min_fast)


class TestConversationStorage(unittest.TestCase):
    def test_atomic_save_and_drive_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local_dir = Path(tmp) / "local_out"
            drive_dir = Path(tmp) / "drive_out"
            drive_dir.mkdir(parents=True, exist_ok=True)

            store = ConversationStore(
                local_dir=local_dir,
                drive_mirror_dir=drive_dir,
                model_label="GLM-5.3-Flash",
                session_id="test_session_01",
            )
            turns = [
                {
                    "timestamp": "2026-12-02T14:00:00+00:00",
                    "user": "最新のMoEについて調べて",
                    "reasoning": "まず検索結果を確認しよう。",
                    "assistant": "最新のMoEではSparse活性化が主流です。",
                    "sources": [{"title": "Example", "url": "https://example.com"}],
                    "stats": {"elapsed_sec": 12.5, "gen_tok_per_sec": 8.4, "completion_tokens": 105},
                }
            ]
            paths = store.save(turns, metadata={"hardware_profile": "A100 80GB High-RAM"}, mirror_to_drive=True)
            self.assertIn("local_md", paths)
            self.assertIn("drive_md", paths)

            md_text = Path(paths["drive_md"]).read_text(encoding="utf-8")
            self.assertIn("Reasoning / Thinking Process", md_text)
            self.assertIn("https://example.com", md_text)
            self.assertIn("8.40 tok/s", md_text)

            loaded = ConversationStore.load_session(paths["drive_json"])
            self.assertEqual(len(loaded["turns"]), 1)
            self.assertEqual(loaded["metadata"]["hardware_profile"], "A100 80GB High-RAM")


class TestNotebookIntegrity(unittest.TestCase):
    def test_notebook_json_and_python_syntax(self) -> None:
        nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "Colab_Heavy_LLM.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)

        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 5)

        full_code = ""
        for idx, cell in enumerate(code_cells):
            src = "".join(cell.get("source", []))
            compile(src, f"Colab_Heavy_LLM.ipynb::cell_{idx}", "exec")
            full_code += "\n" + src

        # Verify repo URL is configured and ToS-safe design has no external tunnels
        self.assertIn("https://github.com/TSN42/Colab_Heavy_LLM.git", full_code)
        for forbidden in ("ngrok", "cloudflared", "share=True", "serve_kernel_port_as_window"):
            self.assertNotIn(forbidden, full_code)


if __name__ == "__main__":
    unittest.main()
