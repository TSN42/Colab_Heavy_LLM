"""Hardware detection and live resource monitoring for Google Colab runtimes."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover - fallback when psutil is absent
    psutil = None


@dataclass(frozen=True)
class HardwareSpec:
    """Detected runtime hardware capabilities."""

    gpu_name: str
    gpu_vram_gb: float
    gpu_free_vram_gb: float
    gpu_count: int
    cuda_version: Optional[str]
    ram_total_gb: float
    ram_available_gb: float
    cpu_cores: int
    disk_path: str
    disk_total_gb: float
    disk_free_gb: float
    is_colab: bool
    drive_mounted: bool
    physical_cpu_cores: int = 0
    compute_capability: Optional[str] = None
    has_avx512_vnni: bool = False

    def __post_init__(self) -> None:
        if self.physical_cpu_cores <= 0:
            object.__setattr__(self, "physical_cpu_cores", max(1, self.cpu_cores // 2 if self.cpu_cores >= 4 else self.cpu_cores))

    @property
    def total_memory_gb(self) -> float:
        """Combined GPU VRAM + available system RAM."""
        return self.gpu_vram_gb + self.ram_available_gb

    @property
    def profile_label(self) -> str:
        """Human-readable tier label (e.g. 'A100 80GB High-RAM')."""
        if self.gpu_count == 0 or self.gpu_vram_gb <= 0:
            ram_tag = "High-RAM" if self.ram_total_gb >= 40 else "Standard-RAM"
            return f"CPU Only ({ram_tag})"

        name = self.gpu_name
        short_gpu = name
        for token in ("H100", "B200", "A100", "L4", "V100", "T4", "RTX PRO 6000", "RTX 4090", "RTX 3090"):
            if token.lower() in name.lower():
                short_gpu = token
                break

        vram_rounded = int(round(self.gpu_vram_gb))
        for canonical in (16, 24, 32, 40, 48, 80, 96):
            if abs(self.gpu_vram_gb - canonical) <= 1.5:
                vram_rounded = canonical
                break
        ram_tag = " High-RAM" if self.ram_total_gb >= 120 else ""
        prefix = f"{self.gpu_count}x " if self.gpu_count > 1 else ""
        return f"{prefix}{short_gpu} {vram_rounded}GB{ram_tag}"


@dataclass(frozen=True)
class LiveMemorySnapshot:
    """Point-in-time VRAM and RAM usage snapshot for UI telemetry."""

    vram_used_gb: float
    vram_total_gb: float
    ram_used_gb: float
    ram_total_gb: float
    disk_free_gb: float


def _run_cmd(cmd: list[str], timeout: int = 8) -> Optional[str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        pass
    return None


def parse_nvidia_smi_query(output: str) -> tuple[str, float, float, int]:
    """Parse `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits`."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        return ("None", 0.0, 0.0, 0)

    names: list[str] = []
    total_mib = 0.0
    free_mib = 0.0
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        names.append(parts[0])
        try:
            total_mib += float(parts[1])
            free_mib += float(parts[2])
        except ValueError:
            continue

    if not names:
        return ("None", 0.0, 0.0, 0)

    return (
        names[0],
        round(total_mib / 1024.0, 2),
        round(free_mib / 1024.0, 2),
        len(names),
    )


def parse_cuda_version(nvidia_smi_text: str) -> Optional[str]:
    """Extract driver-supported CUDA version (e.g. '12.8') from nvidia-smi header."""
    match = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", nvidia_smi_text)
    if match:
        return match.group(1)
    match = re.search(r"release\s+([0-9]+\.[0-9]+)", nvidia_smi_text)
    if match:
        return match.group(1)
    return None


def _detect_ram_gb() -> tuple[float, float]:
    if psutil is not None:
        vm = psutil.virtual_memory()
        return (
            round(vm.total / (1024**3), 2),
            round(vm.available / (1024**3), 2),
        )

    # Linux /proc/meminfo fallback
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        text = meminfo.read_text(encoding="utf-8", errors="ignore")
        total_kb = re.search(r"^MemTotal:\s+(\d+)\s+kB", text, re.MULTILINE)
        avail_kb = re.search(r"^MemAvailable:\s+(\d+)\s+kB", text, re.MULTILINE)
        if total_kb:
            total_gb = int(total_kb.group(1)) / (1024**2)
            avail_gb = int(avail_kb.group(1)) / (1024**2) if avail_kb else total_gb * 0.85
            return (round(total_gb, 2), round(avail_gb, 2))

    # POSIX sysconf fallback (e.g. macOS local dev)
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        total_gb = (page_size * phys_pages) / (1024**3)
        return (round(total_gb, 2), round(total_gb * 0.7, 2))
    except (AttributeError, ValueError, OSError):
        return (0.0, 0.0)


def parse_lscpu_topology(lscpu_text: str) -> tuple[int, bool]:
    """Parse physical core count and AVX-512 VNNI support from `lscpu` output."""
    cores_per_socket = re.search(r"Core\(s\) per socket:\s*(\d+)", lscpu_text)
    sockets = re.search(r"Socket\(s\):\s*(\d+)", lscpu_text)
    physical = 0
    if cores_per_socket:
        c = int(cores_per_socket.group(1))
        s = int(sockets.group(1)) if sockets else 1
        physical = max(1, c * s)
    has_vnni = "avx512_vnni" in lscpu_text.lower()
    return (physical, has_vnni)


def _detect_cpu_topology() -> tuple[int, int, bool]:
    logical = os.cpu_count() or 1
    physical = 0
    has_vnni = False

    lscpu_out = _run_cmd(["lscpu"])
    if lscpu_out:
        physical, has_vnni = parse_lscpu_topology(lscpu_out)

    if physical <= 0 and psutil is not None:
        try:
            physical = int(psutil.cpu_count(logical=False) or 0)
        except Exception:  # noqa: BLE001
            physical = 0

    if physical <= 0:
        physical = max(1, logical // 2 if logical >= 4 else logical)

    return (logical, physical, has_vnni)


def detect_hardware(disk_path: Optional[str] = None) -> HardwareSpec:
    """Detect GPU, CUDA, Compute Capability, System RAM, CPU topology, and disk capacity."""
    is_colab = "COLAB_RELEASE_TAG" in os.environ or Path("/content").exists()
    target_disk = disk_path or ("/content" if Path("/content").exists() else str(Path.cwd()))
    if not Path(target_disk).exists():
        target_disk = str(Path.cwd())

    gpu_name = "None"
    gpu_vram_gb = 0.0
    gpu_free_vram_gb = 0.0
    gpu_count = 0
    cuda_version: Optional[str] = None
    compute_capability: Optional[str] = None

    query_out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ]
    )
    if query_out:
        gpu_name, gpu_vram_gb, gpu_free_vram_gb, gpu_count = parse_nvidia_smi_query(query_out)
        cc_out = _run_cmd(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"])
        if cc_out:
            first_cc = cc_out.splitlines()[0].strip()
            if re.match(r"^\d+\.\d+$", first_cc):
                compute_capability = first_cc
        smi_full = _run_cmd(["nvidia-smi"])
        if smi_full:
            cuda_version = parse_cuda_version(smi_full)
        if not cuda_version:
            nvcc_out = _run_cmd(["nvcc", "--version"])
            if nvcc_out:
                cuda_version = parse_cuda_version(nvcc_out)

    ram_total_gb, ram_available_gb = _detect_ram_gb()
    cpu_cores, physical_cpu_cores, has_avx512_vnni = _detect_cpu_topology()

    usage = shutil.disk_usage(target_disk)
    disk_total_gb = round(usage.total / (1024**3), 2)
    disk_free_gb = round(usage.free / (1024**3), 2)

    drive_mounted = Path("/content/drive/MyDrive").exists()

    return HardwareSpec(
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        gpu_free_vram_gb=gpu_free_vram_gb,
        gpu_count=gpu_count,
        cuda_version=cuda_version,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_available_gb,
        cpu_cores=cpu_cores,
        physical_cpu_cores=physical_cpu_cores,
        compute_capability=compute_capability,
        has_avx512_vnni=has_avx512_vnni,
        disk_path=target_disk,
        disk_total_gb=disk_total_gb,
        disk_free_gb=disk_free_gb,
        is_colab=is_colab,
        drive_mounted=drive_mounted,
    )


def read_live_memory_usage(disk_path: Optional[str] = None) -> LiveMemorySnapshot:
    """Read current VRAM, RAM, and free disk usage for lightweight live telemetry."""
    target_disk = disk_path or ("/content" if Path("/content").exists() else str(Path.cwd()))
    if not Path(target_disk).exists():
        target_disk = str(Path.cwd())

    vram_used = 0.0
    vram_total = 0.0
    out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if out:
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                try:
                    vram_used += float(parts[0]) / 1024.0
                    vram_total += float(parts[1]) / 1024.0
                except ValueError:
                    pass

    ram_total, ram_avail = _detect_ram_gb()
    ram_used = max(0.0, ram_total - ram_avail)
    disk_free = shutil.disk_usage(target_disk).free / (1024**3)

    return LiveMemorySnapshot(
        vram_used_gb=round(vram_used, 2),
        vram_total_gb=round(vram_total, 2),
        ram_used_gb=round(ram_used, 2),
        ram_total_gb=round(ram_total, 2),
        disk_free_gb=round(disk_free, 2),
    )


def format_hardware_markdown(spec: HardwareSpec) -> str:
    """Format a concise Markdown summary of the detected runtime."""
    cuda_str = f"CUDA {spec.cuda_version}" if spec.cuda_version else "N/A"
    cc_str = f", CC {spec.compute_capability}" if spec.compute_capability else ""
    vnni_str = ", AVX-512 VNNI" if spec.has_avx512_vnni else ""
    drive_str = "Mounted (`/content/drive/MyDrive`)" if spec.drive_mounted else "Not mounted"
    effective_model_cap = max(0.0, round(spec.disk_free_gb - 8.0, 1))
    effective_mem_cap = max(0.0, round((spec.gpu_vram_gb - 2.5) + (spec.ram_available_gb - 6.0), 1))

    return (
        f"### Runtime Profile: `{spec.profile_label}`\n"
        f"- **GPU**: {spec.gpu_name} ({spec.gpu_vram_gb:.1f} GB VRAM / {spec.gpu_free_vram_gb:.1f} GB free, {cuda_str}{cc_str})\n"
        f"- **System RAM**: {spec.ram_total_gb:.1f} GB total ({spec.ram_available_gb:.1f} GB available) / "
        f"{spec.physical_cpu_cores} physical cores ({spec.cpu_cores} logical threads{vnni_str})\n"
        f"- **Local Disk** (`{spec.disk_path}`): {spec.disk_free_gb:.1f} GB free / {spec.disk_total_gb:.1f} GB total\n"
        f"- **Practical Model Ceiling**: **~{min(effective_model_cap, effective_mem_cap):.1f} GB** in VRAM+RAM "
        f"(hard disk limit **~{effective_model_cap:.1f} GB**)\n"
        f"- **Google Drive**: {drive_str}"
    )
