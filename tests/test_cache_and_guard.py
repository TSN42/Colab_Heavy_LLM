"""Unit tests for Drive caching, parallel shard restore, CU ledger, Auto-Stop, and Prepare_CPU notebook."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from colab_heavy_llm.hardware import HardwareSpec
from colab_heavy_llm.hf_models import (
    copy_variant_between_dirs,
    download_variant,
    group_gguf_files,
    is_variant_cached,
    parse_model_target,
    resolve_target_from_entries,
)
from colab_heavy_llm.installer import build_cache_key
from colab_heavy_llm.runtime_guard import IdleAutoStopper, SessionCostTracker, estimate_cu_per_hour


def _a100_80_hw() -> HardwareSpec:
    return HardwareSpec(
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


class TestDriveCacheAndParallelRestore(unittest.TestCase):
    def test_parallel_restore_from_drive_cache_and_partial_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            drive_cache = Path(tmp) / "drive_cache"
            local_models = Path(tmp) / "local_models"

            entries = [
                ("UD-Q4_K_XL/model-UD-Q4_K_XL-00001-of-00002.gguf", 1024),
                ("UD-Q4_K_XL/model-UD-Q4_K_XL-00002-of-00002.gguf", 1024),
            ]
            variants, _ = group_gguf_files("unsloth/Qwen3.8-Flash-Next-GGUF", entries)
            variant = variants[0]

            # Populate only 1 shard first -> must NOT be considered cached
            repo_in_drive = drive_cache / "unsloth__Qwen3.8-Flash-Next-GGUF" / "UD-Q4_K_XL"
            repo_in_drive.mkdir(parents=True, exist_ok=True)
            (repo_in_drive / "model-UD-Q4_K_XL-00001-of-00002.gguf").write_bytes(b"A" * 1024)
            self.assertFalse(is_variant_cached(variant, drive_cache))

            # Add second shard -> now valid cache
            (repo_in_drive / "model-UD-Q4_K_XL-00002-of-00002.gguf").write_bytes(b"B" * 1024)
            self.assertTrue(is_variant_cached(variant, drive_cache))

            # download_variant should restore directly from Drive cache without hitting HF Hub
            logs: list[str] = []
            primary = download_variant(
                variant=variant,
                local_dir=local_models,
                drive_cache_dir=drive_cache,
                prefer_drive_cache=True,
                status_callback=logs.append,
            )
            self.assertTrue(primary.is_file())
            self.assertTrue(is_variant_cached(variant, local_models))
            self.assertTrue(any("Google Drive cache" in line for line in logs))

            # Direct copy helper works idempotently
            primary2 = copy_variant_between_dirs(variant, drive_cache, local_models, max_workers=2)
            self.assertEqual(primary, primary2)

    def test_installer_cache_key_format(self) -> None:
        hw = _a100_80_hw()
        key = build_cache_key(hw)
        self.assertTrue(key.startswith("cu130_sm80_"))


class TestRuntimeGuardAndCU(unittest.TestCase):
    def test_cu_rate_and_csv_ledger(self) -> None:
        hw80 = _a100_80_hw()
        self.assertEqual(estimate_cu_per_hour(hw80), 7.5)

        with tempfile.TemporaryDirectory() as tmp:
            local_csv = Path(tmp) / "local_cu.csv"
            drive_csv = Path(tmp) / "drive_cu.csv"
            tracker = SessionCostTracker(
                hw=hw80,
                ledger_path=local_csv,
                mirror_ledger_path=drive_csv,
                started_at=time.monotonic() - 1800.0,  # 30 minutes elapsed
            )
            self.assertAlmostEqual(tracker.estimated_cu, 3.75, delta=0.1)
            tracker.record_checkpoint(model_label="Qwen3.8-Flash-Next [UD-Q4_K_XL]", note="turn_1")

            self.assertTrue(local_csv.is_file())
            self.assertTrue(drive_csv.is_file())
            content = drive_csv.read_text(encoding="utf-8")
            self.assertIn("A100 80GB High-RAM", content)
            self.assertIn("Qwen3.8-Flash-Next [UD-Q4_K_XL]", content)

    def test_idle_auto_stopper_fires_when_idle(self) -> None:
        fired = threading.Event()
        stopper = IdleAutoStopper(
            on_trigger=fired.set,
            check_interval_sec=0.05,
            unassign_runtime=False,
        )
        stopper.set_timeout_minutes(0.002)  # ~0.12s
        self.assertTrue(fired.wait(timeout=2.0))
        self.assertTrue(stopper.triggered)
        stopper.stop()


class TestDirectModelTargetParsing(unittest.TestCase):
    def test_parse_and_resolve_urls_and_repo_quant(self) -> None:
        gb = 1024**3
        entries = [
            ("MTP/mtp-Qwen3.8-Flash-Next-shared-BF16.gguf", 5 * gb),
            ("UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", 24 * gb),
            ("UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf", 24 * gb),
            ("UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf", 24 * gb),
            ("UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf", 23 * gb),
        ]

        # 1. File URL (pointing at shard 1 -> auto-collects all 4 shards, never MTP)
        t_file = parse_model_target(
            "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/main/"
            "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf?download=true"
        )
        self.assertEqual(t_file.kind, "file")
        v_file = resolve_target_from_entries(t_file, entries)
        self.assertEqual(v_file.shard_count, 4)
        self.assertEqual(v_file.total_gb, 95.0)
        self.assertEqual(v_file.quant_name, "UD-Q4_K_XL")

        # 2. Folder URL
        t_dir = parse_model_target(
            "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-Q4_K_XL"
        )
        self.assertEqual(t_dir.kind, "folder")
        v_dir = resolve_target_from_entries(t_dir, entries)
        self.assertEqual(v_dir.shard_count, 4)
        self.assertEqual(v_dir.total_gb, 95.0)

        # 3. repo:quant syntax
        t_quant = parse_model_target("unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL")
        self.assertEqual(t_quant.kind, "quant")
        v_quant = resolve_target_from_entries(t_quant, entries)
        self.assertEqual(v_quant.shard_count, 4)
        self.assertEqual(v_quant.total_gb, 95.0)


class TestPrepareCpuNotebook(unittest.TestCase):
    def test_prepare_cpu_notebook_integrity(self) -> None:
        nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "Prepare_CPU.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)

        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        self.assertEqual(len(code_cells), 4)
        full_code = ""
        for idx, cell in enumerate(code_cells):
            src = "".join(cell.get("source", []))
            compile(src, f"Prepare_CPU.ipynb::cell_{idx}", "exec")
            full_code += "\n" + src

        self.assertIn("https://github.com/TSN42/Colab_Heavy_LLM.git", full_code)
        self.assertIn("prepare_to_drive", full_code)
        self.assertIn("unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL", full_code)


if __name__ == "__main__":
    unittest.main()
