"""Hardware-aware fit classification and llama-server launch parameter planner."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

from .hardware import HardwareSpec
from .hf_models import GGUFVariant


class FitTier(str, Enum):
    """Execution tier based on VRAM, System RAM, and local disk headroom."""

    VRAM_FULL = "vram_full"
    HYBRID_RAM = "hybrid_ram"
    SSD_MMAP = "ssd_mmap"
    DISK_EXCEEDED = "disk_exceeded"


@dataclass(frozen=True)
class LaunchConfig:
    """User-tunable inference settings."""

    n_ctx: int = 16384
    kv_cache_quant: str = "q8_0"  # "f16" | "q8_0" | "q4_0"
    offload_mode: str = "auto"  # "auto" | "moe_cpu" | "manual_n_cpu_moe" | "full_gpu"
    n_cpu_moe: Optional[int] = None
    flash_attn: bool = True
    allow_ssd_mmap: bool = False
    port: int = 8080
    threads: Optional[int] = None
    batch_size: int = 512
    ubatch_size: int = 256
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class LaunchPlan:
    """Evaluated feasibility and concrete llama-server CLI plan."""

    tier: FitTier
    badge: str
    label: str
    summary: str
    speed_hint: str
    estimated_vram_gb: float
    estimated_ram_gb: float
    estimated_disk_gb: float
    kv_cache_gb: float
    offload_strategy: str
    requires_mmap_opt_in: bool
    warnings: tuple[str, ...]
    server_args: tuple[str, ...]
    estimated_dl_min_fast: float = 0.0
    estimated_dl_min_single: float = 0.0

    @property
    def can_launch(self) -> bool:
        if self.tier == FitTier.DISK_EXCEEDED:
            return False
        if self.tier == FitTier.SSD_MMAP and self.requires_mmap_opt_in:
            return False
        return True


def estimate_kv_cache_gb(model_gb: float, n_ctx: int, kv_cache_quant: str) -> float:
    """Conservatively estimate KV cache VRAM footprint (GB)."""
    quant_factor = {"f16": 1.0, "q8_0": 0.55, "q4_0": 0.30}.get(kv_cache_quant, 0.55)
    # Approximate base KV bytes per 1K context scales sub-linearly with model size (GQA/MLA).
    if model_gb >= 100:
        base_per_1k_f16 = 0.28
    elif model_gb >= 40:
        base_per_1k_f16 = 0.22
    elif model_gb >= 15:
        base_per_1k_f16 = 0.14
    else:
        base_per_1k_f16 = 0.08

    est = (n_ctx / 1024.0) * base_per_1k_f16 * quant_factor
    return round(max(0.4, est), 2)


def estimate_download_minutes(model_gb: float) -> tuple[float, float]:
    """Estimate download duration in minutes: (parallel hf_transfer ~180MB/s, single-stream ~56MB/s)."""
    if model_gb <= 0:
        return (0.0, 0.0)
    model_mb = model_gb * 1024.0
    fast_min = round(model_mb / (180.0 * 60.0), 1)
    single_min = round(model_mb / (56.3 * 60.0), 1)
    return (max(0.1, fast_min), max(0.2, single_min))


def _is_qwen38_flash_next(repo_id: str) -> bool:
    return "qwen3.8-flash-next" in repo_id.lower() or "qwen4exp" in repo_id.lower()


def build_launch_plan(
    hw: HardwareSpec,
    variant: GGUFVariant,
    config: Optional[LaunchConfig] = None,
    model_path: Optional[str | Path] = None,
) -> LaunchPlan:
    """Classify fit tier and build optimal llama-server arguments for the hardware."""
    cfg = config or LaunchConfig()
    model_gb = variant.total_gb
    kv_gb = estimate_kv_cache_gb(model_gb, cfg.n_ctx, cfg.kv_cache_quant)
    dl_fast_min, dl_single_min = estimate_download_minutes(model_gb)
    is_qwen_next = _is_qwen38_flash_next(variant.repo_id)

    # Conservative headroom margins to avoid OOM/ENOSPC crashes on Colab VMs.
    vram_reserve_gb = 2.5 if hw.gpu_vram_gb >= 20 else 1.2
    vram_usable_gb = max(0.0, hw.gpu_vram_gb - vram_reserve_gb)
    ram_reserve_gb = 6.0 if hw.ram_total_gb >= 40 else 2.5
    ram_usable_gb = max(0.0, hw.ram_available_gb - ram_reserve_gb)
    disk_reserve_gb = 8.0
    disk_usable_gb = max(0.0, hw.disk_free_gb - disk_reserve_gb)

    warnings: list[str] = []
    if not variant.complete:
        warnings.append(
            f"Incomplete shard set detected ({variant.shard_count}/{variant.expected_shards} files)."
        )
    if is_qwen_next:
        warnings.append(
            "Qwen3.8-Flash-Next (qwen4exp): 51B N-gram embedding table offloads cleanly to RAM with minimal speed loss. "
            "Requires a recent ggml-org/llama.cpp build; if looping occurs on long context, try FP16 KV cache and temp=1.0."
        )

    # Determine tier
    if model_gb > disk_usable_gb:
        tier = FitTier.DISK_EXCEEDED
        badge = "🔴"
        label = "Disk Exceeded"
        est_vram = 0.0
        est_ram = 0.0
        speed_hint = "Cannot download (insufficient local disk)"
        strategy = "blocked"
        summary = (
            f"Model requires {model_gb:.1f} GB, exceeding usable local disk "
            f"({disk_usable_gb:.1f} GB after {disk_reserve_gb:.0f} GB safety margin)."
        )
        warnings.append("Choose a smaller quantization (e.g. UD-Q2_K_XL / IQ2_XXS) or clear /content/models.")
        requires_opt_in = False
    elif hw.gpu_count > 0 and (model_gb + kv_gb) <= vram_usable_gb:
        tier = FitTier.VRAM_FULL
        badge = "🟢"
        label = "VRAM Full"
        est_vram = round(model_gb + kv_gb, 2)
        est_ram = 1.5
        speed_hint = "Fast (~25-90+ tok/s on A100)"
        strategy = "full_gpu"
        summary = (
            f"Fits completely inside GPU VRAM ({est_vram:.1f} / {vram_usable_gb:.1f} GB usable). "
            "Maximum speed and responsiveness."
        )
        requires_opt_in = False
    elif (model_gb + kv_gb) <= (vram_usable_gb + ram_usable_gb):
        tier = FitTier.HYBRID_RAM
        badge = "🟡"
        label = "VRAM + RAM Hybrid"
        est_vram = round(min(vram_usable_gb, model_gb + kv_gb), 2)
        est_ram = round(max(0.0, (model_gb + kv_gb) - est_vram) + 2.0, 2)
        if is_qwen_next:
            if est_ram <= 45.0:
                speed_hint = "Fast Hybrid (~15-35+ tok/s; 125B MoE largely in A100 VRAM, 51B N-gram in RAM)"
            else:
                speed_hint = "Practical Hybrid (~4-15 tok/s; 6B active MoE + RAM-offloaded N-gram/experts)"
            strategy = "moe_hybrid" if cfg.offload_mode != "auto" else "auto_fit"
        elif variant.is_moe_hint:
            speed_hint = "Practical (~3-18 tok/s for sparse MoE; attention in VRAM, experts in RAM)"
            strategy = "moe_hybrid" if cfg.offload_mode != "auto" else "auto_fit"
        else:
            speed_hint = "Slow (~0.4-3 tok/s for dense CPU offload; best for patience/quality tasks)"
            strategy = "auto_fit"
            warnings.append(
                "This looks like a Dense model exceeding VRAM. Generation will be slow; "
                "MoE models perform much faster in VRAM+RAM hybrid mode."
            )
        summary = (
            f"Spans GPU VRAM (~{est_vram:.1f} GB) + System RAM (~{est_ram:.1f} GB). "
            f"Total usable memory: {vram_usable_gb + ram_usable_gb:.1f} GB."
        )
        requires_opt_in = False
    else:
        tier = FitTier.SSD_MMAP
        badge = "🟠"
        label = "SSD mmap (Extreme)"
        est_vram = round(vram_usable_gb, 2)
        est_ram = round(ram_usable_gb, 2)
        spill_gb = round((model_gb + kv_gb) - (vram_usable_gb + ram_usable_gb), 1)
        speed_hint = "Very slow (~0.05-0.4 tok/s; SSD streaming via mmap — for non-urgent deep tasks)"
        strategy = "ssd_mmap"
        summary = (
            f"Exceeds VRAM+RAM by ~{spill_gb:.1f} GB, but fits on disk ({model_gb:.1f} / {disk_usable_gb:.1f} GB). "
            "Requires explicit SSD mmap opt-in."
        )
        warnings.append(
            "Model exceeds combined VRAM + System RAM. Expect very slow generation via OS mmap paging; "
            "enable auto-save so long runs are never lost."
        )
        requires_opt_in = not cfg.allow_ssd_mmap

    # Build concrete llama-server CLI arguments
    args: list[str] = []
    if tier != FitTier.DISK_EXCEEDED:
        resolved_model = str(model_path) if model_path is not None else variant.primary_file
        # Use physical cores for token decode (-t) to avoid HyperThreading bandwidth contention on Xeon KVM,
        # and full logical threads for prompt batch processing (-tb).
        decode_threads = cfg.threads or max(2, hw.physical_cpu_cores)
        batch_threads = max(decode_threads, hw.cpu_cores)

        args.extend(
            [
                "-m",
                resolved_model,
                "--host",
                "127.0.0.1",  # Strictly localhost-only: no public tunnel / ToS-safe on Colab free tier
                "--port",
                str(cfg.port),
                "-c",
                str(cfg.n_ctx),
                "-t",
                str(decode_threads),
                "-tb",
                str(batch_threads),
                "-b",
                str(cfg.batch_size),
                "-ub",
                str(cfg.ubatch_size),
                "--jinja",
                "--metrics",
            ]
        )

        if cfg.flash_attn and hw.gpu_count > 0:
            args.extend(["--flash-attn", "on"])

        if cfg.kv_cache_quant in {"q8_0", "q4_0"}:
            args.extend(["-ctk", cfg.kv_cache_quant, "-ctv", cfg.kv_cache_quant])

        if tier == FitTier.VRAM_FULL or cfg.offload_mode == "full_gpu":
            args.extend(["-ngl", "999", "--fit", "on"])
        elif tier == FitTier.HYBRID_RAM:
            if cfg.offload_mode == "moe_cpu":
                args.extend(["--fit", "off", "-ngl", "999", "--cpu-moe"])
            elif cfg.offload_mode == "manual_n_cpu_moe" and cfg.n_cpu_moe is not None:
                args.extend(["--fit", "off", "-ngl", "999", "--n-cpu-moe", str(max(0, cfg.n_cpu_moe))])
            else:
                # Default: rely on modern llama.cpp's runtime virtual-allocation auto-fitter.
                args.extend(["-ngl", "999", "--fit", "on"])
        elif tier == FitTier.SSD_MMAP:
            # Keep mmap enabled (default in llama.cpp) and avoid mlock so OS can page from SSD safely.
            if variant.is_moe_hint:
                args.extend(["--fit", "off", "-ngl", "999", "--cpu-moe"])
            else:
                # Place proportional layers on GPU while letting OS mmap spill the remainder cleanly.
                gpu_ratio = min(0.95, max(0.0, (vram_usable_gb - kv_gb) / max(model_gb, 1.0)))
                est_gpu_layers = max(0, int(round(gpu_ratio * 64)))
                args.extend(["--fit", "off", "-ngl", str(est_gpu_layers)])

        if cfg.extra_args:
            args.extend(cfg.extra_args)

    return LaunchPlan(
        tier=tier,
        badge=badge,
        label=label,
        summary=summary,
        speed_hint=speed_hint,
        estimated_vram_gb=est_vram,
        estimated_ram_gb=est_ram,
        estimated_disk_gb=model_gb,
        kv_cache_gb=kv_gb,
        offload_strategy=strategy,
        requires_mmap_opt_in=requires_opt_in,
        warnings=tuple(warnings),
        server_args=tuple(args),
        estimated_dl_min_fast=dl_fast_min,
        estimated_dl_min_single=dl_single_min,
    )


def recommend_variants(
    hw: HardwareSpec,
    variants: list[GGUFVariant] | tuple[GGUFVariant, ...],
    config: Optional[LaunchConfig] = None,
) -> dict[str, Optional[tuple[GGUFVariant, LaunchPlan]]]:
    """Return both 'balanced' (sweet-spot speed+quality) and 'max_quality' (highest precision that fits)."""
    if not variants:
        return {"balanced": None, "max_quality": None}

    evaluated = [(v, build_launch_plan(hw, v, config=config)) for v in variants if v.complete]
    if not evaluated:
        evaluated = [(v, build_launch_plan(hw, v, config=config)) for v in variants]

    # Guard against unknown tiny auxiliary GGUFs (e.g. standalone BF16 helper heads in a 100GB+ repo).
    max_total_gb = max((v.total_gb for v, _ in evaluated), default=0.0)
    if max_total_gb >= 40.0:
        non_outlier = [
            item
            for item in evaluated
            if not (item[0].quality_score >= 95 and item[0].total_gb < max_total_gb * 0.15)
        ]
        if non_outlier:
            evaluated = non_outlier

    fit_ram_or_vram = [
        (v, p) for v, p in evaluated if p.tier in {FitTier.VRAM_FULL, FitTier.HYBRID_RAM}
    ]
    if not fit_ram_or_vram:
        mmap_only = [(v, p) for v, p in evaluated if p.tier == FitTier.SSD_MMAP]
        if mmap_only:
            mmap_only.sort(key=lambda item: item[0].total_bytes)
            return {"balanced": mmap_only[0], "max_quality": mmap_only[-1]}
        return {"balanced": evaluated[0], "max_quality": evaluated[0]}

    # Max quality: highest quantization score that still fits in VRAM+RAM (and disk).
    max_q = max(fit_ram_or_vram, key=lambda item: (item[0].quality_score, item[0].total_bytes))

    # Balanced sweet spot: prefer 4-bit+ (quality_score >= 58) with small RAM spill (<= 45 GB),
    # or full VRAM fit. This naturally picks e.g. UD-Q4_K_XL (~95 GB) on A100 80GB for Qwen3.8-Flash-Next
    # while still exposing Q8_0 (~188 GB) as `max_quality`.
    sweet_spot = [
        (v, p)
        for v, p in fit_ram_or_vram
        if v.quality_score >= 58 and (p.tier == FitTier.VRAM_FULL or p.estimated_ram_gb <= 48.0)
    ]
    if sweet_spot:
        balanced = max(
            sweet_spot,
            key=lambda item: (
                1 if item[1].tier == FitTier.VRAM_FULL else 0,
                1 if item[0].is_dynamic_quant else 0,
                item[0].quality_score,
                -item[1].estimated_ram_gb,
            ),
        )
    else:
        balanced = max_q

    return {"balanced": balanced, "max_quality": max_q}


def recommend_best_variant(
    hw: HardwareSpec,
    variants: list[GGUFVariant] | tuple[GGUFVariant, ...],
    config: Optional[LaunchConfig] = None,
) -> Optional[tuple[GGUFVariant, LaunchPlan]]:
    """Select the recommended variant for the current runtime."""
    return recommend_variants(hw, variants, config=config)["balanced"]
