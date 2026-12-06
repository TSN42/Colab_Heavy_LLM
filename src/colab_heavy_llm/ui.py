"""Colab ToS-safe ipywidgets UI for model search, launch planning, and web-grounded chat."""

from __future__ import annotations

import html
import os
import threading
from pathlib import Path
from typing import Any, Optional

from .chat_engine import ChatEngine, ChatTurnResult, split_reasoning_and_content
from .hardware import HardwareSpec, detect_hardware, format_hardware_markdown, read_live_memory_usage
from .hf_models import (
    CURATED_PRESETS,
    DEFAULT_MODEL_TARGET,
    DEFAULT_REPO_ID,
    GGUFVariant,
    HFModelSummary,
    RepoInspection,
    clear_downloaded_models,
    download_variant,
    inspect_gguf_repo,
    is_drive_cache_available,
    is_variant_cached,
    parse_model_target,
    resolve_model_target,
    search_gguf_models,
)
from .installer import LlamaCppInstallation, ensure_llama_cpp
from .planner import FitTier, LaunchConfig, LaunchPlan, build_launch_plan, recommend_variants
from .runtime_guard import IdleAutoStopper, SessionCostTracker, unassign_colab_runtime
from .server import LlamaServerManager
from .storage import ConversationStore
from .web_search import WebSearchClient


def _esc(text: str) -> str:
    return html.escape(text or "")


def _format_multiline_html(text: str) -> str:
    return _esc(text).replace("\n", "<br>")


class ColabHeavyLLMApp:
    """Stateful notebook workbench connecting hardware, HF search, llama-server, and chat."""

    def __init__(
        self,
        models_dir: str | Path = "/content/models",
        outputs_dir: str | Path = "/content/outputs",
        drive_outputs_dir: str | Path = "/content/drive/MyDrive/colab_heavy_llm_outputs",
        drive_cache_dir: str | Path = "/content/drive/MyDrive/colab_heavy_llm_cache",
        llama_dir: str | Path = "/content/llama_bin",
        port: int = 8080,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.outputs_dir = Path(outputs_dir)
        self.drive_outputs_dir = Path(drive_outputs_dir)
        self.drive_cache_dir = Path(drive_cache_dir)
        self.drive_models_cache_dir = self.drive_cache_dir / "models"
        self.drive_llama_cache_dir = self.drive_cache_dir / "llama_bin"
        self.llama_dir = Path(llama_dir)
        self.port = port

        self.hw: HardwareSpec = detect_hardware()
        self.installation: Optional[LlamaCppInstallation] = None
        self.server = LlamaServerManager(log_dir=self.outputs_dir / "logs")
        self.cost_tracker = SessionCostTracker(
            hw=self.hw,
            ledger_path=self.outputs_dir / "cu_ledger.csv",
            mirror_ledger_path=self.drive_outputs_dir / "cu_ledger.csv",
        )
        self.auto_stopper = IdleAutoStopper(on_trigger=self._handle_auto_stop)
        self.chat_engine: Optional[ChatEngine] = None
        self.store: Optional[ConversationStore] = None

        self._search_results: list[HFModelSummary] = []
        self._current_inspection: Optional[RepoInspection] = None
        self._current_variants: dict[str, GGUFVariant] = {}
        self._selected_variant: Optional[GGUFVariant] = None
        self._selected_plan: Optional[LaunchPlan] = None
        self._stop_event = threading.Event()
        self._busy = False

    def _handle_auto_stop(self) -> None:
        self.server.stop()
        self.cost_tracker.record_checkpoint(
            model_label=self.server.current_model_label,
            note="idle_auto_stop",
        )

    def setup_runtime(
        self,
        allow_source_fallback: bool = True,
        force_reinstall: bool = False,
    ) -> LlamaCppInstallation:
        """Detect hardware and install official llama.cpp CUDA binary (with Drive cache)."""
        self.hw = detect_hardware()
        self.cost_tracker.hw = self.hw
        print(format_hardware_markdown(self.hw))
        print(f"- **Estimated Burn Rate**: ~{self.cost_tracker.cu_per_hour:.1f} CU/hour")
        print("\nSetting up official ggml-org/llama.cpp...")
        self.installation = ensure_llama_cpp(
            hw=self.hw,
            install_dir=self.llama_dir,
            drive_cache_dir=self.drive_llama_cache_dir,
            allow_source_fallback=allow_source_fallback,
            force_reinstall=force_reinstall,
            status_callback=print,
        )
        return self.installation

    def _reference_a100_80_hw(self) -> HardwareSpec:
        return HardwareSpec(
            gpu_name="NVIDIA A100-SXM4-80GB (Target)",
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

    def search_and_display(
        self,
        query: str = "",
        author: str = "",
        sort: str = "downloads",
        limit: int = 15,
        token: Optional[str] = None,
    ) -> list[HFModelSummary]:
        """Synchronously search Hugging Face GGUF models and render a clean clickable table."""
        from IPython.display import HTML, display

        results = search_gguf_models(query=query, author=author, sort=sort, limit=limit, token=token)
        if not results:
            print("No matching GGUF repositories found.")
            return []

        rows = []
        for idx, m in enumerate(results, start=1):
            hf_url = f"https://huggingface.co/{m.repo_id}/tree/main"
            moe = "MoE" if m.is_moe_hint else "-"
            rows.append(
                f"<tr><td>{idx}</td>"
                f"<td><code>{_esc(m.repo_id)}</code></td>"
                f"<td><a href='{_esc(hf_url)}' target='_blank' rel='noopener'>Browse Files</a></td>"
                f"<td style='text-align:right;'>{m.downloads:,}</td>"
                f"<td style='text-align:right;'>{m.likes:,}</td>"
                f"<td>{moe}</td>"
                f"<td>{_esc(m.last_modified)}</td></tr>"
            )
        table_html = (
            "<div style='overflow-x:auto;'>"
            "<table style='border-collapse:collapse;width:100%;font-size:13px;'>"
            "<thead><tr style='background:#f3f4f6;text-align:left;'>"
            "<th>#</th><th>Repo ID</th><th>HF Files</th><th>Downloads</th><th>Likes</th><th>Arch</th><th>Updated</th>"
            "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div>"
            "<p style='font-size:12px;color:#555;'>Tip: Click <b>Browse Files</b> to copy any GGUF file/folder URL directly, "
            "or inspect a repo in the cell below.</p>"
        )
        display(HTML(table_html))
        return results

    def inspect_and_display(
        self,
        repo_or_url: str = DEFAULT_REPO_ID,
        token: Optional[str] = None,
        for_a100_80gb: bool = False,
    ) -> RepoInspection:
        """Synchronously list all standalone GGUF variants, exact filenames, and hardware fit."""
        from IPython.display import HTML, display

        parsed = parse_model_target(repo_or_url)
        hw_ref = self._reference_a100_80_hw() if for_a100_80gb else detect_hardware()
        inspection = inspect_gguf_repo(parsed.repo_id, token=token)

        if not inspection.variants:
            print(f"No standalone GGUF base models found in {parsed.repo_id}.")
            return inspection

        recs = recommend_variants(hw_ref, inspection.variants)
        rec_k = recs["balanced"][0].quant_name if recs["balanced"] else ""
        max_k = recs["max_quality"][0].quant_name if recs["max_quality"] else ""
        drive_ok = is_drive_cache_available(self.drive_models_cache_dir)

        rows = []
        for v in inspection.variants:
            p = build_launch_plan(hw_ref, v)
            copy_spec = f"{v.repo_id}:{v.quant_name}"
            flags = []
            if is_variant_cached(v, self.models_dir):
                flags.append("⚡Local")
            elif drive_ok and is_variant_cached(v, self.drive_models_cache_dir):
                flags.append("⚡Drive")
            if v.quant_name == rec_k:
                flags.append("★Recommended")
            if v.quant_name == max_k and max_k != rec_k:
                flags.append("★Max Quality")
            rows.append(
                f"<tr>"
                f"<td><code>{_esc(copy_spec)}</code></td>"
                f"<td style='text-align:right;'><b>{v.total_gb:.2f} GB</b></td>"
                f"<td style='text-align:center;'>{v.shard_count}</td>"
                f"<td>{p.badge} {_esc(p.label)}</td>"
                f"<td>{' '.join(flags)}</td>"
                f"<td style='font-size:11px;'><code>{_esc(v.primary_file)}</code></td>"
                f"</tr>"
            )

        aux_note = ""
        if inspection.auxiliary_files or inspection.mmproj_files:
            aux_list = [*inspection.auxiliary_files, *inspection.mmproj_files]
            aux_preview = ", ".join(f"<code>{_esc(f)}</code>" for f in aux_list[:8])
            aux_note = (
                f"<p style='font-size:12px;color:#6b7280;'>"
                f"Excluded non-base auxiliary GGUF files ({len(aux_list)}): {aux_preview}</p>"
            )

        hf_url = f"https://huggingface.co/{inspection.repo_id}/tree/main"
        html_out = (
            f"<div><b>Repository:</b> <a href='{_esc(hf_url)}' target='_blank' rel='noopener'>"
            f"<code>{_esc(inspection.repo_id)}</code></a> "
            f"(Fit evaluated for: <code>{_esc(hw_ref.profile_label)}</code>)</div>"
            "<div style='overflow-x:auto;margin-top:6px;'>"
            "<table style='border-collapse:collapse;width:100%;font-size:13px;'>"
            "<thead><tr style='background:#f3f4f6;text-align:left;'>"
            "<th>Copy to MODEL_TARGET</th><th>Total Size</th><th>Shards</th><th>Fit Tier</th><th>Notes</th><th>Primary File</th>"
            "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div>"
            + aux_note
        )
        display(HTML(html_out))
        return inspection

    def prepare_to_drive(
        self,
        model_target: str = DEFAULT_MODEL_TARGET,
        token: Optional[str] = None,
        max_workers: int = 8,
    ) -> Path:
        """Download a specific HF URL / `repo:quant` directly into Google Drive cache with full visibility."""
        if not is_drive_cache_available(self.drive_models_cache_dir):
            raise RuntimeError(
                f"Google Drive is not mounted ({self.drive_models_cache_dir}). Run the Drive mount cell first."
            )

        hw_ref = self._reference_a100_80_hw()
        variant, _ = resolve_model_target(model_target, hw=hw_ref, token=token)
        plan = build_launch_plan(hw_ref, variant)

        print(f"Target Repo : {variant.repo_id}")
        print(f"Quantization: {variant.quant_name} ({variant.total_gb:.2f} GB, {variant.shard_count} file(s))")
        print(f"A100 80G Fit: {plan.badge} {plan.label} — {plan.speed_hint}")
        print("Files to download:")
        for rel in variant.files:
            print(f"  - {rel}")
        print(f"Destination : {self.drive_models_cache_dir}\n")

        primary = download_variant(
            variant=variant,
            local_dir=self.drive_models_cache_dir,
            prefer_drive_cache=False,
            save_to_drive_cache=False,
            token=token,
            max_workers=max_workers,
            status_callback=print,
        )
        print(
            f"\nDone! Cached in Google Drive: {primary}\n"
            f"In Colab_Heavy_LLM.ipynb (A100), set MODEL_TARGET = \"{variant.repo_id}:{variant.quant_name}\" to restore & launch."
        )
        return primary

    def launch_target(
        self,
        model_target: str = DEFAULT_MODEL_TARGET,
        n_ctx: int = 16384,
        kv_cache_quant: str = "q8_0",
        offload_mode: str = "auto",
        n_cpu_moe: Optional[int] = None,
        allow_ssd_mmap: bool = False,
        prefer_drive_cache: bool = True,
        save_to_drive_cache: bool = False,
        token: Optional[str] = None,
        max_workers: int = 8,
    ) -> str:
        """Synchronously resolve, verify, download/restore, and start llama-server with clear stdout progress."""
        self.hw = detect_hardware()
        self.cost_tracker.hw = self.hw
        if self.installation is None:
            self.setup_runtime(allow_source_fallback=True)

        variant, _ = resolve_model_target(model_target, hw=self.hw, token=token)
        cfg = LaunchConfig(
            n_ctx=int(n_ctx),
            kv_cache_quant=kv_cache_quant,
            offload_mode=offload_mode,
            n_cpu_moe=n_cpu_moe,
            allow_ssd_mmap=allow_ssd_mmap,
            port=self.port,
        )
        plan = build_launch_plan(self.hw, variant, config=cfg)

        print(f"=== Selected Model ===")
        print(f"Repo / Quant : {variant.repo_id} [{variant.quant_name}]")
        print(f"Total Size   : {variant.total_gb:.2f} GB ({variant.shard_count} file(s))")
        for rel in variant.files:
            print(f"  - {rel}")
        print(f"Hardware Fit : {plan.badge} {plan.label}")
        print(f"Summary      : {plan.summary}")
        print(f"Speed Hint   : {plan.speed_hint}")
        print(f"Est. Memory  : VRAM ~{plan.estimated_vram_gb:.1f} GB (KV ~{plan.kv_cache_gb:.1f} GB) | RAM ~{plan.estimated_ram_gb:.1f} GB")
        for w in plan.warnings:
            print(f"[Notice] {w}")

        if not plan.can_launch:
            raise RuntimeError(
                f"Launch blocked ({plan.badge} {plan.label}): {plan.summary}\n"
                "If this is an SSD mmap model, set ALLOW_SSD_MMAP = True to opt in."
            )

        self.auto_stopper.set_busy(True)
        try:
            primary_path = download_variant(
                variant=variant,
                local_dir=self.models_dir,
                drive_cache_dir=self.drive_models_cache_dir,
                prefer_drive_cache=prefer_drive_cache,
                save_to_drive_cache=save_to_drive_cache,
                token=token,
                max_workers=max_workers,
                status_callback=print,
            )
            self.hw = detect_hardware()
            final_plan = build_launch_plan(self.hw, variant, config=cfg, model_path=primary_path)
            assert self.installation is not None
            url = self.server.start(
                installation=self.installation,
                plan=final_plan,
                model_label=f"{variant.repo_id} [{variant.quant_name}]",
                status_callback=print,
            )
            self._init_chat_session(variant, final_plan)
            self.cost_tracker.record_checkpoint(
                model_label=f"{variant.repo_id} [{variant.quant_name}]",
                note="server_started",
            )
            print(f"\nREADY on {url}! Run the Chat UI cell below.")
            return url
        finally:
            self.auto_stopper.set_busy(False)

    def _init_chat_session(self, variant: GGUFVariant, plan: LaunchPlan) -> None:
        label = f"{variant.repo_id} [{variant.quant_name}]"
        self.store = ConversationStore(
            local_dir=self.outputs_dir,
            drive_mirror_dir=self.drive_outputs_dir,
            model_label=f"{variant.repo_id.split('/')[-1]}_{variant.quant_name}",
        )
        self.chat_engine = ChatEngine(
            base_url=self.server.base_url,
            web_client=WebSearchClient(region="jp-jp"),
            store=self.store,
            session_metadata={
                "model_label": label,
                "repo_id": variant.repo_id,
                "quant_name": variant.quant_name,
                "model_gb": variant.total_gb,
                "fit_tier": f"{plan.badge} {plan.label}",
                "hardware_profile": self.hw.profile_label,
            },
        )

    def render_model_selector(
        self,
        default_repo_id: str = DEFAULT_REPO_ID,
        auto_inspect_default: bool = True,
    ) -> Any:
        """Render the interactive Hugging Face GGUF search, fit planner, and server launcher."""
        import ipywidgets as widgets
        from IPython.display import display

        self.hw = detect_hardware()

        # --- Hardware banner ---
        hw_banner = widgets.HTML(self._render_hw_banner_html())

        # --- Preset selector ---
        preset_options = [
            (f"[{p['category']}] {p['repo_id']} — {p['note']}", p["repo_id"])
            for p in CURATED_PRESETS
        ]
        preset_values = [p["repo_id"] for p in CURATED_PRESETS]
        initial_preset = default_repo_id if default_repo_id in preset_values else preset_values[0]
        preset_dropdown = widgets.Dropdown(
            options=preset_options,
            value=initial_preset,
            description="Presets:",
            layout=widgets.Layout(width="82%"),
        )
        preset_load_btn = widgets.Button(
            description="Inspect Preset",
            button_style="info",
            icon="search",
            layout=widgets.Layout(width="17%"),
        )

        # --- HF free search ---
        search_input = widgets.Text(
            placeholder="e.g. DeepSeek, Qwen3, GLM-5, MiniMax, Llama-4 ...",
            description="HF Search:",
            layout=widgets.Layout(width="42%"),
        )
        author_input = widgets.Text(
            value="",
            placeholder="optional author (e.g. unsloth, bartowski)",
            description="Author:",
            layout=widgets.Layout(width="26%"),
        )
        sort_dropdown = widgets.Dropdown(
            options=[
                ("Downloads", "downloads"),
                ("Trending", "trendingScore"),
                ("Likes", "likes"),
                ("Recently Updated", "lastModified"),
            ],
            value="downloads",
            description="Sort:",
            layout=widgets.Layout(width="18%"),
        )
        search_btn = widgets.Button(
            description="Search HF",
            button_style="primary",
            icon="search",
            layout=widgets.Layout(width="13%"),
        )

        search_results_dropdown = widgets.Dropdown(
            options=[("(Run HF Search or pick a Preset above)", "")],
            description="Results:",
            layout=widgets.Layout(width="82%"),
        )
        inspect_result_btn = widgets.Button(
            description="Inspect Selected",
            button_style="info",
            layout=widgets.Layout(width="17%"),
        )

        # --- Direct Repo ID input ---
        direct_repo_input = widgets.Text(
            value=default_repo_id,
            placeholder="org/repo-name-GGUF",
            description="Repo ID:",
            layout=widgets.Layout(width="62%"),
        )
        hf_token_input = widgets.Password(
            value=os.environ.get("HF_TOKEN", ""),
            placeholder="optional HF token (for gated models)",
            description="HF Token:",
            layout=widgets.Layout(width="37%"),
        )

        # --- Variant selection & fit preview ---
        variant_dropdown = widgets.Dropdown(
            options=[("(Inspect a repository first)", "")],
            description="Quant:",
            layout=widgets.Layout(width="99%"),
        )
        plan_card = widgets.HTML(
            "<div style='padding:10px;border:1px solid #ccc;border-radius:6px;background:#f8f9fa;'>"
            "Select a preset or search Hugging Face to inspect GGUF quantizations and compute hardware fit."
            "</div>"
        )

        # --- Advanced tuning controls ---
        ctx_dropdown = widgets.Dropdown(
            options=[("8K", 8192), ("16K (Default)", 16384), ("32K", 32768), ("64K", 65536), ("128K", 131072)],
            value=16384,
            description="Context:",
            layout=widgets.Layout(width="24%"),
        )
        kv_dropdown = widgets.Dropdown(
            options=[("Q8_0 (Balanced)", "q8_0"), ("Q4_0 (Save VRAM)", "q4_0"), ("FP16 (Max Quality)", "f16")],
            value="q8_0",
            description="KV Cache:",
            layout=widgets.Layout(width="26%"),
        )
        offload_dropdown = widgets.Dropdown(
            options=[
                ("Auto (--fit on)", "auto"),
                ("All MoE Experts -> CPU (--cpu-moe)", "moe_cpu"),
                ("Manual N MoE Layers -> CPU", "manual_n_cpu_moe"),
                ("Force Full GPU (-ngl 999)", "full_gpu"),
            ],
            value="auto",
            description="Offload:",
            layout=widgets.Layout(width="32%"),
        )
        n_cpu_moe_input = widgets.IntText(
            value=24,
            description="N CPU MoE:",
            layout=widgets.Layout(width="17%"),
            disabled=True,
        )
        allow_mmap_checkbox = widgets.Checkbox(
            value=False,
            description="Allow SSD mmap Extreme Mode (🟠 slower than RAM, enables RAM-exceeding models)",
            indent=False,
            layout=widgets.Layout(width="99%"),
        )
        tuning_box = widgets.VBox(
            [
                widgets.HBox([ctx_dropdown, kv_dropdown, offload_dropdown, n_cpu_moe_input]),
                allow_mmap_checkbox,
            ]
        )
        tuning_acc = widgets.Accordion(children=[tuning_box])
        tuning_acc.set_title(0, "Advanced Memory & Context Settings")
        tuning_acc.selected_index = None

        # --- Drive cache options (simple 2-toggle fast-path) ---
        drive_ready = is_drive_cache_available(self.drive_models_cache_dir)
        prefer_drive_chk = widgets.Checkbox(
            value=True,
            description="Restore from Google Drive cache if available (fast CU-saving path)",
            indent=False,
            disabled=not drive_ready,
            layout=widgets.Layout(width="52%"),
        )
        save_drive_chk = widgets.Checkbox(
            value=False,
            description="Also save downloaded model to Drive cache",
            indent=False,
            disabled=not drive_ready,
            layout=widgets.Layout(width="46%"),
        )

        # --- Action buttons & status log ---
        launch_btn = widgets.Button(
            description="Download & Launch Server",
            button_style="success",
            icon="rocket",
            layout=widgets.Layout(width="32%"),
            disabled=True,
        )
        stop_btn = widgets.Button(
            description="Stop Server",
            button_style="danger",
            icon="stop",
            layout=widgets.Layout(width="16%"),
        )
        logs_btn = widgets.Button(
            description="Refresh Logs",
            button_style="",
            icon="file-text",
            layout=widgets.Layout(width="18%"),
        )
        clear_cache_btn = widgets.Button(
            description="Clear Model Cache",
            button_style="warning",
            icon="trash",
            layout=widgets.Layout(width="20%"),
        )
        status_html = widgets.HTML("<b>Status:</b> Idle")
        log_output = widgets.Textarea(
            value="",
            placeholder="Download & llama-server logs will appear here...",
            layout=widgets.Layout(width="99%", height="150px"),
            disabled=True,
        )

        def current_launch_config() -> LaunchConfig:
            return LaunchConfig(
                n_ctx=int(ctx_dropdown.value),
                kv_cache_quant=str(kv_dropdown.value),
                offload_mode=str(offload_dropdown.value),
                n_cpu_moe=int(n_cpu_moe_input.value) if offload_dropdown.value == "manual_n_cpu_moe" else None,
                allow_ssd_mmap=bool(allow_mmap_checkbox.value),
                port=self.port,
            )

        def update_plan_display(*_args: Any) -> None:
            key = variant_dropdown.value
            variant = self._current_variants.get(key)
            if variant is None:
                launch_btn.disabled = True
                return
            self._selected_variant = variant
            plan = build_launch_plan(self.hw, variant, config=current_launch_config())
            self._selected_plan = plan
            plan_card.value = self._render_plan_card_html(variant, plan)
            launch_btn.disabled = not plan.can_launch

        def inspect_repo(repo_id: str) -> None:
            repo_id = repo_id.strip()
            if not repo_id:
                status_html.value = "<b>Status:</b> Please enter or select a repository ID."
                return
            direct_repo_input.value = repo_id
            status_html.value = f"<b>Status:</b> Inspecting GGUF files in <code>{_esc(repo_id)}</code>..."
            try:
                token = hf_token_input.value.strip() or None
                inspection = inspect_gguf_repo(repo_id, token=token)
                self._current_inspection = inspection
                if not inspection.variants:
                    variant_dropdown.options = [("(No GGUF files found in this repo)", "")]
                    plan_card.value = (
                        "<div style='padding:10px;border:1px solid #e0a800;border-radius:6px;background:#fff3cd;'>"
                        f"No <code>.gguf</code> files found in <code>{_esc(repo_id)}</code>. "
                        "Try searching with a GGUF publisher such as <code>unsloth</code> or <code>bartowski</code>."
                        "</div>"
                    )
                    launch_btn.disabled = True
                    status_html.value = "<b>Status:</b> No GGUF files found."
                    return

                cfg = current_launch_config()
                recs = recommend_variants(self.hw, inspection.variants, config=cfg)
                rec_key = recs["balanced"][0].quant_name if recs["balanced"] else ""
                max_key = recs["max_quality"][0].quant_name if recs["max_quality"] else ""

                self._current_variants = {}
                options: list[tuple[str, str]] = []
                for v in inspection.variants:
                    p = build_launch_plan(self.hw, v, config=cfg)
                    tags_str = ""
                    if is_variant_cached(v, self.models_dir):
                        tags_str += " ⚡Local"
                    elif drive_ready and is_variant_cached(v, self.drive_models_cache_dir):
                        tags_str += " ⚡Drive Cached"
                    if v.quant_name == rec_key:
                        tags_str += " ★Recommended"
                    if v.quant_name == max_key and max_key != rec_key:
                        tags_str += " ★Max Quality"
                    shards = f", {v.shard_count} shards" if v.shard_count > 1 else ""
                    moe_tag = " [MoE]" if v.is_moe_hint else ""
                    label = f"{p.badge} {v.quant_name} — {v.total_gb:.2f} GB{shards}{moe_tag} ({p.label}){tags_str}"
                    self._current_variants[v.quant_name] = v
                    options.append((label, v.quant_name))

                variant_dropdown.options = options
                if rec_key and rec_key in self._current_variants:
                    variant_dropdown.value = rec_key
                update_plan_display()
                status_html.value = (
                    f"<b>Status:</b> Found {len(inspection.variants)} GGUF quantization variant(s) in "
                    f"<code>{_esc(repo_id)}</code>."
                )
            except Exception as exc:  # noqa: BLE001
                status_html.value = f"<b style='color:#c0392b;'>Error:</b> {_esc(str(exc))}"

        def on_search_clicked(_btn: Any) -> None:
            status_html.value = "<b>Status:</b> Searching Hugging Face Hub for GGUF models..."
            try:
                token = hf_token_input.value.strip() or None
                results = search_gguf_models(
                    query=search_input.value,
                    author=author_input.value,
                    sort=str(sort_dropdown.value),
                    limit=25,
                    token=token,
                )
                self._search_results = results
                if not results:
                    search_results_dropdown.options = [("(No matching GGUF models found)", "")]
                    status_html.value = "<b>Status:</b> No matching GGUF repositories found."
                    return
                opts = []
                for m in results:
                    moe_tag = " [MoE]" if m.is_moe_hint else ""
                    gated_tag = " [Gated]" if m.gated else ""
                    lbl = f"{m.repo_id}{moe_tag}{gated_tag}  (↓{m.downloads:,} | ♥{m.likes:,})"
                    opts.append((lbl, m.repo_id))
                search_results_dropdown.options = opts
                search_results_dropdown.value = results[0].repo_id
                status_html.value = f"<b>Status:</b> Found {len(results)} GGUF repo(s). Click 'Inspect Selected'."
            except Exception as exc:  # noqa: BLE001
                status_html.value = f"<b style='color:#c0392b;'>Search Error:</b> {_esc(str(exc))}"

        def on_offload_change(change: dict[str, Any]) -> None:
            n_cpu_moe_input.disabled = change["new"] != "manual_n_cpu_moe"
            update_plan_display()

        def append_log(msg: str) -> None:
            lines = log_output.value.splitlines()[-80:] if log_output.value else []
            lines.append(msg)
            log_output.value = "\n".join(lines)
            status_html.value = f"<b>Status:</b> {_esc(msg)}"

        def on_launch_clicked(_btn: Any) -> None:
            if self._busy:
                return
            variant = self._selected_variant
            if variant is None:
                return
            if self.installation is None:
                append_log("llama.cpp not installed yet; installing automatically...")
                try:
                    self.installation = ensure_llama_cpp(
                        hw=self.hw,
                        install_dir=self.llama_dir,
                        drive_cache_dir=self.drive_llama_cache_dir,
                        status_callback=append_log,
                    )
                except Exception as exc:  # noqa: BLE001
                    append_log(f"Install failed: {exc}")
                    return

            self._busy = True
            launch_btn.disabled = True
            cfg = current_launch_config()
            token = hf_token_input.value.strip() or None

            def _worker() -> None:
                self.auto_stopper.set_busy(True)
                try:
                    primary_path = download_variant(
                        variant=variant,
                        local_dir=self.models_dir,
                        drive_cache_dir=self.drive_models_cache_dir,
                        prefer_drive_cache=bool(prefer_drive_chk.value),
                        save_to_drive_cache=bool(save_drive_chk.value),
                        token=token,
                        status_callback=append_log,
                    )
                    self.hw = detect_hardware()
                    hw_banner.value = self._render_hw_banner_html()
                    final_plan = build_launch_plan(
                        self.hw,
                        variant,
                        config=cfg,
                        model_path=primary_path,
                    )
                    if not final_plan.can_launch:
                        raise RuntimeError(final_plan.summary)

                    assert self.installation is not None
                    self.server.start(
                        installation=self.installation,
                        plan=final_plan,
                        model_label=f"{variant.repo_id} [{variant.quant_name}]",
                        status_callback=append_log,
                    )
                    self._init_chat_session(variant, final_plan)
                    self.cost_tracker.record_checkpoint(
                        model_label=f"{variant.repo_id} [{variant.quant_name}]",
                        note="server_started",
                    )
                    append_log(
                        f"READY! Run the Chat UI cell below to start talking to {variant.repo_id} [{variant.quant_name}]."
                    )
                except Exception as exc:  # noqa: BLE001
                    append_log(f"Launch error: {exc}")
                finally:
                    self._busy = False
                    self.auto_stopper.set_busy(False)
                    launch_btn.disabled = False

            threading.Thread(target=_worker, daemon=True).start()

        def on_stop_clicked(_btn: Any) -> None:
            self.server.stop()
            append_log("llama-server stopped.")

        def on_logs_clicked(_btn: Any) -> None:
            recent = self.server.get_recent_logs(60)
            log_output.value = recent or "(No server logs yet)"

        def on_clear_cache_clicked(_btn: Any) -> None:
            if self.server.is_running:
                self.server.stop()
            freed = clear_downloaded_models(self.models_dir)
            self.hw = detect_hardware()
            hw_banner.value = self._render_hw_banner_html()
            update_plan_display()
            append_log(f"Cleared downloaded models ({freed:.2f} GiB freed). Disk free: {self.hw.disk_free_gb:.1f} GB.")

        preset_load_btn.on_click(lambda _b: inspect_repo(str(preset_dropdown.value)))
        search_btn.on_click(on_search_clicked)
        inspect_result_btn.on_click(lambda _b: inspect_repo(str(search_results_dropdown.value)))
        direct_repo_input.on_submit(lambda w: inspect_repo(w.value))
        variant_dropdown.observe(update_plan_display, names="value")
        ctx_dropdown.observe(update_plan_display, names="value")
        kv_dropdown.observe(update_plan_display, names="value")
        offload_dropdown.observe(on_offload_change, names="value")
        n_cpu_moe_input.observe(update_plan_display, names="value")
        allow_mmap_checkbox.observe(update_plan_display, names="value")
        launch_btn.on_click(on_launch_clicked)
        stop_btn.on_click(on_stop_clicked)
        logs_btn.on_click(on_logs_clicked)
        clear_cache_btn.on_click(on_clear_cache_clicked)

        container = widgets.VBox(
            [
                hw_banner,
                widgets.HTML("<b>1. Choose a Curated Frontier Model OR Search Hugging Face GGUF</b>"),
                widgets.HBox([preset_dropdown, preset_load_btn]),
                widgets.HBox([search_input, author_input, sort_dropdown, search_btn]),
                widgets.HBox([search_results_dropdown, inspect_result_btn]),
                widgets.HBox([direct_repo_input, hf_token_input]),
                widgets.HTML("<b>2. Select Quantization & Review Hardware Fit</b>"),
                variant_dropdown,
                plan_card,
                widgets.HBox([prefer_drive_chk, save_drive_chk]),
                tuning_acc,
                widgets.HBox([launch_btn, stop_btn, logs_btn, clear_cache_btn]),
                status_html,
                log_output,
            ],
            layout=widgets.Layout(width="100%"),
        )
        display(container)

        if auto_inspect_default and default_repo_id:
            inspect_repo(default_repo_id)

        return None

    def render_chat_ui(self) -> Any:
        """Render the ToS-safe in-notebook chat UI with streaming, web search, reasoning fold, and auto-save."""
        import ipywidgets as widgets
        from IPython.display import display

        if self.chat_engine is None:
            # Allow launching UI even if user started server manually
            self.store = ConversationStore(
                local_dir=self.outputs_dir,
                drive_mirror_dir=self.drive_outputs_dir,
                model_label=self.server.current_model_label or "local_llm",
            )
            self.chat_engine = ChatEngine(
                base_url=self.server.base_url,
                web_client=WebSearchClient(region="jp-jp"),
                store=self.store,
                session_metadata={"model_label": self.server.current_model_label or "local_llm"},
            )

        header_html = widgets.HTML(self._render_chat_header_html())
        refresh_mem_btn = widgets.Button(description="Refresh Telemetry", icon="refresh", layout=widgets.Layout(width="160px"))

        web_mode_dropdown = widgets.Dropdown(
            options=[
                ("Web Search: Auto Tool Calling", "tool_calling"),
                ("Web Search: Always Pre-search", "pre_search"),
                ("Web Search: Off", "off"),
            ],
            value="tool_calling",
            layout=widgets.Layout(width="25%"),
        )
        region_dropdown = widgets.Dropdown(
            options=[("Japan (jp-jp)", "jp-jp"), ("Worldwide (wt-wt)", "wt-wt"), ("US (us-en)", "us-en")],
            value="jp-jp",
            layout=widgets.Layout(width="15%"),
        )
        autostop_dropdown = widgets.Dropdown(
            options=[
                ("Auto-Stop: Off", 0),
                ("Auto-Stop: 15m idle", 15),
                ("Auto-Stop: 30m idle", 30),
                ("Auto-Stop: 60m idle", 60),
            ],
            value=30,
            layout=widgets.Layout(width="20%"),
        )
        self.auto_stopper.set_timeout_minutes(30)
        autosave_chk = widgets.Checkbox(value=True, description="Auto-save", indent=False, layout=widgets.Layout(width="12%"))
        drive_chk = widgets.Checkbox(
            value=bool(self.store and self.store.drive_available),
            description="Mirror to Drive",
            indent=False,
            layout=widgets.Layout(width="16%"),
        )

        # Generation controls accordion
        system_prompt_area = widgets.Textarea(
            value=self.chat_engine.system_prompt,
            description="System:",
            layout=widgets.Layout(width="99%", height="70px"),
        )
        temp_slider = widgets.FloatSlider(value=0.6, min=0.0, max=1.5, step=0.05, description="Temp:", layout=widgets.Layout(width="45%"))
        max_tokens_input = widgets.IntText(value=4096, description="Max tokens:", layout=widgets.Layout(width="25%"))
        clear_btn = widgets.Button(description="New Session", button_style="warning", icon="trash", layout=widgets.Layout(width="20%"))

        gen_acc = widgets.Accordion(
            children=[
                widgets.VBox([system_prompt_area, widgets.HBox([temp_slider, max_tokens_input, clear_btn])])
            ]
        )
        gen_acc.set_title(0, "Generation & System Prompt Settings")
        gen_acc.selected_index = None

        chat_display = widgets.HTML(
            value=self._render_chat_history_html(),
            layout=widgets.Layout(
                width="99%",
                min_height="320px",
                max_height="560px",
                overflow_y="auto",
                border="1px solid #d0d7de",
                padding="12px",
            ),
        )
        live_status = widgets.HTML("<i>Ready.</i>")

        prompt_input = widgets.Textarea(
            placeholder="Ask a complex question, paste code/documents, or request live web research...",
            layout=widgets.Layout(width="99%", height="95px"),
        )
        send_btn = widgets.Button(description="Send", button_style="primary", icon="paper-plane", layout=widgets.Layout(width="20%"))
        stop_gen_btn = widgets.Button(description="Stop Generation", button_style="danger", icon="stop", layout=widgets.Layout(width="20%"), disabled=True)
        save_info_html = widgets.HTML(self._render_save_info_html())

        def refresh_header(*_args: Any) -> None:
            header_html.value = self._render_chat_header_html()

        def on_clear(_btn: Any) -> None:
            assert self.chat_engine is not None
            self.chat_engine.reset()
            self.store = ConversationStore(
                local_dir=self.outputs_dir,
                drive_mirror_dir=self.drive_outputs_dir,
                model_label=self.server.current_model_label or "local_llm",
            )
            self.chat_engine.store = self.store
            chat_display.value = self._render_chat_history_html()
            save_info_html.value = self._render_save_info_html()
            live_status.value = "<i>Started a fresh conversation session.</i>"

        def on_stop_gen(_btn: Any) -> None:
            self._stop_event.set()
            live_status.value = "<b>Stopping generation...</b>"

        def on_send(_btn: Any) -> None:
            assert self.chat_engine is not None
            user_text = prompt_input.value.strip()
            if not user_text or self._busy:
                return
            if not self.server.is_running:
                live_status.value = "<b style='color:#c0392b;'>Server is not running. Launch a model in the cell above first.</b>"
                return

            self._busy = True
            self._stop_event.clear()
            send_btn.disabled = True
            stop_gen_btn.disabled = False
            prompt_input.value = ""

            self.chat_engine.system_prompt = system_prompt_area.value
            self.chat_engine.web_client.region = str(region_dropdown.value)

            stream_state = {"reasoning": "", "content": "", "status": "Thinking..."}

            def render_live() -> None:
                r_parsed, c_parsed = split_reasoning_and_content(stream_state["content"], stream_state["reasoning"])
                streaming_block = (
                    "<div style='margin-top:12px;padding:10px;border-left:4px solid #0969da;background:#f6f8fa;'>"
                    f"<div><b>User</b></div><div style='margin-bottom:8px;'>{_format_multiline_html(user_text)}</div>"
                    f"<div style='color:#57606a;font-size:12px;margin-bottom:6px;'>⏳ {_esc(stream_state['status'])}</div>"
                )
                if r_parsed:
                    streaming_block += (
                        "<details open style='margin-bottom:8px;background:#fff;padding:6px;border:1px solid #ddd;'>"
                        "<summary><b>Reasoning (streaming)</b></summary>"
                        f"<div style='font-size:12px;color:#555;'>{_format_multiline_html(r_parsed)}</div></details>"
                    )
                if c_parsed:
                    streaming_block += f"<div><b>Assistant</b></div><div>{_format_multiline_html(c_parsed)}</div>"
                streaming_block += "</div>"
                chat_display.value = self._render_chat_history_html() + streaming_block

            def on_event(ev: dict[str, Any]) -> None:
                ev_type = ev.get("type")
                if ev_type == "status":
                    stream_state["status"] = ev.get("text", "")
                    live_status.value = f"<b>Status:</b> {_esc(stream_state['status'])}"
                elif ev_type == "reasoning_delta":
                    stream_state["reasoning"] += ev.get("text", "")
                    stream_state["status"] = "Reasoning..."
                elif ev_type == "content_delta":
                    stream_state["content"] += ev.get("text", "")
                    stream_state["status"] = "Generating answer..."
                render_live()

            render_live()

            def _worker() -> None:
                self.auto_stopper.set_busy(True)
                try:
                    assert self.chat_engine is not None
                    result: ChatTurnResult = self.chat_engine.send(
                        user_message=user_text,
                        temperature=float(temp_slider.value),
                        max_tokens=int(max_tokens_input.value),
                        web_search_mode=str(web_mode_dropdown.value),
                        auto_save=bool(autosave_chk.value),
                        mirror_to_drive=bool(drive_chk.value),
                        stop_event=self._stop_event,
                        on_event=on_event,
                    )
                    self.cost_tracker.record_checkpoint(
                        model_label=self.server.current_model_label,
                        note=f"turn_{len(self.chat_engine.turns)}",
                    )
                    chat_display.value = self._render_chat_history_html()
                    save_info_html.value = self._render_save_info_html(result.saved_paths)
                    prefill_part = f"prefill {result.prompt_tok_per_sec:.1f} | " if result.prompt_tok_per_sec else ""
                    live_status.value = (
                        f"<b>Done:</b> {result.elapsed_sec:.1f}s | "
                        f"{prefill_part}decode {result.gen_tok_per_sec:.2f} tok/s | "
                        f"{result.completion_tokens} tokens"
                    )
                    refresh_header()
                except Exception as exc:  # noqa: BLE001
                    live_status.value = f"<b style='color:#c0392b;'>Generation Error:</b> {_esc(str(exc))}"
                finally:
                    self._busy = False
                    self.auto_stopper.set_busy(False)
                    send_btn.disabled = False
                    stop_gen_btn.disabled = True

            threading.Thread(target=_worker, daemon=True).start()

        def on_autostop_change(change: dict[str, Any]) -> None:
            mins = int(change["new"])
            self.auto_stopper.set_timeout_minutes(mins)
            live_status.value = (
                f"<i>Idle Auto-Stop enabled: {mins} min (stops server & releases Colab runtime).</i>"
                if mins > 0
                else "<i>Idle Auto-Stop disabled.</i>"
            )

        refresh_mem_btn.on_click(refresh_header)
        autostop_dropdown.observe(on_autostop_change, names="value")
        clear_btn.on_click(on_clear)
        send_btn.on_click(on_send)
        stop_gen_btn.on_click(on_stop_gen)

        container = widgets.VBox(
            [
                widgets.HBox([header_html, refresh_mem_btn]),
                widgets.HBox([web_mode_dropdown, region_dropdown, autostop_dropdown, autosave_chk, drive_chk]),
                gen_acc,
                chat_display,
                live_status,
                prompt_input,
                widgets.HBox([send_btn, stop_gen_btn, save_info_html]),
            ],
            layout=widgets.Layout(width="100%"),
        )
        display(container)
        return None

    def render_cpu_preparer(
        self,
        default_repo_id: str = DEFAULT_REPO_ID,
        auto_inspect_default: bool = True,
    ) -> Any:
        """Render a lightweight CPU-runtime UI to pre-download GGUF models directly into Google Drive cache."""
        import ipywidgets as widgets
        from IPython.display import display

        # Reference A100 80GB High-RAM profile so CPU users can see what fits on their target GPU!
        target_a100_80 = HardwareSpec(
            gpu_name="NVIDIA A100-SXM4-80GB (Target)",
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

        drive_ok = is_drive_cache_available(self.drive_models_cache_dir)
        banner_color = "#14532d" if drive_ok else "#7f1d1d"
        banner_msg = (
            f"Google Drive Cache Ready: <code>{_esc(str(self.drive_models_cache_dir))}</code> "
            "(CPU runtime burns ~0.05–0.1 CU/h — ideal for pre-downloading large GGUFs!)"
            if drive_ok
            else "Google Drive is NOT mounted! Run the Drive mount cell above first."
        )
        banner = widgets.HTML(
            f"<div style='padding:10px 14px;border-radius:8px;background:{banner_color};color:#fff;margin-bottom:8px;'>"
            f"<b>CPU Pre-Download Cache Preparer</b><br><span style='font-size:12px;'>{banner_msg}</span></div>"
        )

        preset_options = [(f"[{p['category']}] {p['repo_id']}", p["repo_id"]) for p in CURATED_PRESETS]
        preset_dd = widgets.Dropdown(options=preset_options, value=default_repo_id, description="Preset:", layout=widgets.Layout(width="78%"))
        preset_btn = widgets.Button(description="Inspect", button_style="info", layout=widgets.Layout(width="20%"))
        search_txt = widgets.Text(placeholder="Search Hugging Face GGUF...", description="HF Search:", layout=widgets.Layout(width="58%"))
        search_btn = widgets.Button(description="Search", button_style="primary", layout=widgets.Layout(width="18%"))
        results_dd = widgets.Dropdown(options=[("(Search results appear here)", "")], description="Results:", layout=widgets.Layout(width="78%"))
        inspect_res_btn = widgets.Button(description="Inspect", button_style="info", layout=widgets.Layout(width="20%"))
        token_txt = widgets.Password(value=os.environ.get("HF_TOKEN", ""), placeholder="optional HF token", description="HF Token:", layout=widgets.Layout(width="50%"))

        variant_dd = widgets.Dropdown(options=[("(Inspect a model first)", "")], description="Quant:", layout=widgets.Layout(width="99%"))
        dl_btn = widgets.Button(
            description="Download Directly to Google Drive Cache",
            button_style="success",
            icon="cloud-download",
            disabled=not drive_ok,
            layout=widgets.Layout(width="45%"),
        )
        status_lbl = widgets.HTML("<b>Status:</b> Idle")
        variants_map: dict[str, GGUFVariant] = {}

        def do_inspect(repo_id: str) -> None:
            repo_id = repo_id.strip()
            if not repo_id:
                return
            status_lbl.value = f"<b>Status:</b> Inspecting <code>{_esc(repo_id)}</code>..."
            try:
                ins = inspect_gguf_repo(repo_id, token=token_txt.value.strip() or None)
                if not ins.variants:
                    variant_dd.options = [("(No GGUF files found)", "")]
                    status_lbl.value = "<b>Status:</b> No GGUF files found."
                    return
                recs = recommend_variants(target_a100_80, ins.variants)
                rec_k = recs["balanced"][0].quant_name if recs["balanced"] else ""
                max_k = recs["max_quality"][0].quant_name if recs["max_quality"] else ""
                variants_map.clear()
                opts = []
                for v in ins.variants:
                    p = build_launch_plan(target_a100_80, v)
                    cached_tag = " ⚡Already in Drive" if is_variant_cached(v, self.drive_models_cache_dir) else ""
                    star = " ★A100-80G Recommended" if v.quant_name == rec_k else (" ★Max Quality" if v.quant_name == max_k else "")
                    lbl = f"{p.badge} {v.quant_name} — {v.total_gb:.2f} GB ({v.shard_count} files){cached_tag}{star}"
                    variants_map[v.quant_name] = v
                    opts.append((lbl, v.quant_name))
                variant_dd.options = opts
                if rec_k in variants_map:
                    variant_dd.value = rec_k
                status_lbl.value = f"<b>Status:</b> Found {len(ins.variants)} variant(s) (fit shown for A100 80GB High-RAM)."
            except Exception as exc:  # noqa: BLE001
                status_lbl.value = f"<b style='color:#c0392b;'>Error:</b> {_esc(str(exc))}"

        def on_search(_b: Any) -> None:
            try:
                res = search_gguf_models(query=search_txt.value, limit=20, token=token_txt.value.strip() or None)
                results_dd.options = [(f"{m.repo_id} (↓{m.downloads:,})", m.repo_id) for m in res] or [("(No results)", "")]
            except Exception as exc:  # noqa: BLE001
                status_lbl.value = f"<b style='color:#c0392b;'>Search Error:</b> {_esc(str(exc))}"

        def on_dl(_b: Any) -> None:
            v = variants_map.get(str(variant_dd.value))
            if not v or not drive_ok:
                return
            dl_btn.disabled = True

            def _worker() -> None:
                try:
                    download_variant(
                        variant=v,
                        local_dir=self.drive_models_cache_dir,
                        prefer_drive_cache=False,
                        save_to_drive_cache=False,
                        token=token_txt.value.strip() or None,
                        max_workers=8,
                        status_callback=lambda m: setattr(status_lbl, "value", f"<b>Status:</b> {_esc(m)}"),
                    )
                    status_lbl.value = (
                        f"<b style='color:#14532d;'>Done!</b> Cached <code>{_esc(v.repo_id)} [{_esc(v.quant_name)}]</code> "
                        "in Google Drive. Now switch to A100 in Colab_Heavy_LLM.ipynb to launch immediately."
                    )
                except Exception as exc:  # noqa: BLE001
                    status_lbl.value = f"<b style='color:#c0392b;'>Download Error:</b> {_esc(str(exc))}"
                finally:
                    dl_btn.disabled = False

            threading.Thread(target=_worker, daemon=True).start()

        preset_btn.on_click(lambda _b: do_inspect(str(preset_dd.value)))
        search_btn.on_click(on_search)
        inspect_res_btn.on_click(lambda _b: do_inspect(str(results_dd.value)))
        dl_btn.on_click(on_dl)

        box = widgets.VBox(
            [
                banner,
                widgets.HBox([preset_dd, preset_btn]),
                widgets.HBox([search_txt, search_btn]),
                widgets.HBox([results_dd, inspect_res_btn]),
                token_txt,
                variant_dd,
                dl_btn,
                status_lbl,
            ],
            layout=widgets.Layout(width="100%"),
        )
        display(box)
        if auto_inspect_default and default_repo_id:
            do_inspect(default_repo_id)
        return None

    def run_batch_tasks(
        self,
        prompts: list[str],
        web_search_mode: str = "tool_calling",
        max_tokens: int = 4096,
        temperature: float = 0.5,
        mirror_to_drive: bool = True,
        reset_between_tasks: bool = True,
        auto_disconnect: bool = False,
    ) -> list[ChatTurnResult]:
        """Run a list of heavy prompts sequentially, auto-saving every result (and optionally unassigning Colab)."""
        if self.chat_engine is None or not self.server.is_running:
            raise RuntimeError("Server is not running. Launch a model first.")

        self.auto_stopper.set_busy(True)
        results: list[ChatTurnResult] = []
        try:
            for idx, prompt in enumerate(prompts, start=1):
                print(f"\n=== Task {idx}/{len(prompts)} ===")
                if reset_between_tasks:
                    self.chat_engine.messages.clear()
                res = self.chat_engine.send(
                    user_message=prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    web_search_mode=web_search_mode,
                    auto_save=True,
                    mirror_to_drive=mirror_to_drive,
                    on_event=lambda ev: print(f"  [status] {ev['text']}") if ev.get("type") == "status" else None,
                )
                results.append(res)
                self.cost_tracker.record_checkpoint(
                    model_label=self.server.current_model_label,
                    note=f"batch_{idx}_of_{len(prompts)}",
                )
                prefill_str = f"prefill {res.prompt_tok_per_sec:.1f} | " if res.prompt_tok_per_sec else ""
                print(
                    f"Completed in {res.elapsed_sec:.1f}s ({prefill_str}decode {res.gen_tok_per_sec:.2f} tok/s). "
                    f"Session: {self.cost_tracker.format_inline()}\nSaved: {res.saved_paths}"
                )
        finally:
            self.auto_stopper.set_busy(False)
            if auto_disconnect:
                print("\nBatch finished. Stopping server & releasing Colab runtime to save CU...")
                self.server.stop()
                self.cost_tracker.record_checkpoint(
                    model_label=self.server.current_model_label,
                    note="batch_auto_disconnect",
                )
                unassign_colab_runtime()
        return results

    def _render_hw_banner_html(self) -> str:
        drive_badge = "Drive Mounted" if self.hw.drive_mounted else "Drive Not Mounted"
        cc_part = f", CC {self.hw.compute_capability}" if self.hw.compute_capability else ""
        return (
            "<div style='padding:10px 14px;border-radius:8px;background:#1f2937;color:#f9fafb;margin-bottom:8px;'>"
            f"<div style='font-size:15px;font-weight:700;'>Runtime: {_esc(self.hw.profile_label)}</div>"
            f"<div style='font-size:12px;color:#d1d5db;margin-top:4px;'>"
            f"GPU: {_esc(self.hw.gpu_name)} ({self.hw.gpu_vram_gb:.1f} GB VRAM, CUDA {_esc(self.hw.cuda_version or 'N/A')}{cc_part}) | "
            f"CPU: {self.hw.physical_cpu_cores}C/{self.hw.cpu_cores}T | "
            f"RAM: {self.hw.ram_available_gb:.1f} / {self.hw.ram_total_gb:.1f} GB | "
            f"Disk Free: {self.hw.disk_free_gb:.1f} GB | {drive_badge}"
            "</div></div>"
        )

    def _render_plan_card_html(self, variant: GGUFVariant, plan: LaunchPlan) -> str:
        bg_map = {
            FitTier.VRAM_FULL: "#eafaf1",
            FitTier.HYBRID_RAM: "#fef9e7",
            FitTier.SSD_MMAP: "#fdf2e9",
            FitTier.DISK_EXCEEDED: "#fdedec",
        }
        border_map = {
            FitTier.VRAM_FULL: "#27ae60",
            FitTier.HYBRID_RAM: "#f1c40f",
            FitTier.SSD_MMAP: "#e67e22",
            FitTier.DISK_EXCEEDED: "#e74c3c",
        }
        bg = bg_map[plan.tier]
        border = border_map[plan.tier]
        warn_html = ""
        if plan.warnings:
            items = "".join(f"<li>{_esc(w)}</li>" for w in plan.warnings)
            warn_html = f"<ul style='margin:6px 0 0 18px;color:#8a4b08;font-size:12px;'>{items}</ul>"

        cmd_preview = " ".join(plan.server_args) if plan.server_args else "(blocked)"
        return (
            f"<div style='padding:12px;border:2px solid {border};border-radius:8px;background:{bg};margin:6px 0;'>"
            f"<div style='font-size:14px;font-weight:700;'>{plan.badge} {_esc(plan.label)} — "
            f"<code>{_esc(variant.repo_id)}</code> [{_esc(variant.quant_name)}] ({variant.total_gb:.2f} GB)</div>"
            f"<div style='font-size:13px;margin-top:4px;'>{_esc(plan.summary)}</div>"
            f"<div style='font-size:12px;color:#333;margin-top:4px;'>"
            f"<b>Speed hint:</b> {_esc(plan.speed_hint)}<br>"
            f"<b>Estimated footprint:</b> VRAM ~{plan.estimated_vram_gb:.1f} GB (incl. KV ~{plan.kv_cache_gb:.1f} GB) | "
            f"RAM ~{plan.estimated_ram_gb:.1f} GB | Disk ~{plan.estimated_disk_gb:.1f} GB<br>"
            f"<b>Estimated download:</b> ~{plan.estimated_dl_min_fast:.1f}–{plan.estimated_dl_min_single:.1f} min "
            f"(parallel hf_transfer vs single-stream)"
            f"</div>"
            f"{warn_html}"
            f"<details style='margin-top:6px;font-size:11px;'><summary>llama-server arguments</summary>"
            f"<code>{_esc(cmd_preview)}</code></details>"
            "</div>"
        )

    def _render_chat_header_html(self) -> str:
        snap = read_live_memory_usage()
        status = "🟢 Running" if self.server.is_running else "🔴 Stopped"
        model = self.server.current_model_label or "(no model loaded)"
        cu_info = self.cost_tracker.format_inline()
        return (
            "<div style='padding:8px 12px;border-radius:6px;background:#f3f4f6;border:1px solid #d1d5db;flex:1;'>"
            f"<b>{status}</b> <code>{_esc(model)}</code> &nbsp;|&nbsp; "
            f"VRAM: {snap.vram_used_gb:.1f}/{snap.vram_total_gb:.1f} GB &nbsp;|&nbsp; "
            f"RAM: {snap.ram_used_gb:.1f}/{snap.ram_total_gb:.1f} GB &nbsp;|&nbsp; "
            f"Disk: {snap.disk_free_gb:.1f} GB &nbsp;|&nbsp; {_esc(cu_info)}"
            "</div>"
        )

    def _render_save_info_html(self, saved_paths: Optional[dict[str, str]] = None) -> str:
        if saved_paths:
            drive_part = f" + Drive (<code>{_esc(saved_paths['drive_md'])}</code>)" if "drive_md" in saved_paths else ""
            return f"<span style='font-size:12px;color:#1b5e20;'>Saved: <code>{_esc(saved_paths.get('local_md', ''))}</code>{drive_part}</span>"
        if self.store:
            return f"<span style='font-size:12px;color:#555;'>Session file: <code>{_esc(str(self.store.markdown_path))}</code></span>"
        return ""

    def _render_chat_history_html(self) -> str:
        if not self.chat_engine or not self.chat_engine.turns:
            return (
                "<div style='color:#6b7280;padding:24px;text-align:center;'>"
                "No messages yet. Ask a question below — answers, reasoning, and web sources are auto-saved every turn."
                "</div>"
            )

        blocks: list[str] = []
        for idx, turn in enumerate(self.chat_engine.turns, start=1):
            user_html = _format_multiline_html(turn.get("user", ""))
            ans_html = _format_multiline_html(turn.get("assistant", ""))
            reasoning = (turn.get("reasoning") or "").strip()
            sources = turn.get("sources") or []
            stats = turn.get("stats") or {}

            parts = [
                "<div style='margin-bottom:14px;padding-bottom:10px;border-bottom:1px solid #e5e7eb;'>",
                f"<div style='background:#eef2ff;padding:8px 10px;border-radius:6px;margin-bottom:8px;'>"
                f"<b>You (#{idx})</b><br>{user_html}</div>",
            ]

            if sources:
                src_items = "".join(
                    f"<li><a href='{_esc(s.get('url', ''))}' target='_blank' rel='noopener'>{_esc(s.get('title', s.get('url', '')))}</a></li>"
                    for s in sources
                )
                parts.append(
                    f"<details style='margin-bottom:6px;font-size:12px;'>"
                    f"<summary><b>Web Search Sources ({len(sources)})</b></summary>"
                    f"<ul style='margin:4px 0 4px 18px;'>{src_items}</ul></details>"
                )

            if reasoning:
                parts.append(
                    f"<details style='margin-bottom:8px;background:#f9fafb;padding:6px 8px;border:1px solid #e5e7eb;border-radius:6px;'>"
                    f"<summary style='cursor:pointer;font-size:12px;color:#4b5563;'><b>Reasoning / Thinking Process</b></summary>"
                    f"<div style='font-size:12px;color:#4b5563;margin-top:4px;'>{_format_multiline_html(reasoning)}</div></details>"
                )

            parts.append(f"<div style='padding:4px 6px;'><b>Assistant</b><br>{ans_html}</div>")

            if stats:
                prefill = f"⚡ Prefill: {stats['prompt_tok_per_sec']:.1f} tok/s | " if stats.get("prompt_tok_per_sec") else ""
                parts.append(
                    f"<div style='font-size:11px;color:#6b7280;margin-top:6px;'>"
                    f"⏱ {stats.get('elapsed_sec', 0):.1f}s | "
                    f"{prefill}"
                    f"Decode: {stats.get('gen_tok_per_sec', 0):.2f} tok/s | "
                    f"Tokens: {stats.get('completion_tokens', 0)}"
                    "</div>"
                )

            parts.append("</div>")
            blocks.append("".join(parts))

        return "".join(blocks)
