"""Automated installation of official ggml-org/llama.cpp CUDA binaries with source fallback."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .hardware import HardwareSpec

LLAMA_CPP_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
LLAMA_CPP_REPO_URL = "https://github.com/ggml-org/llama.cpp.git"

_CUDA_ASSET_RE = re.compile(
    r"^(?P<prefix>cudart-)?llama-[^-]+-bin-ubuntu-cuda-(?P<cuda>\d+(?:\.\d+)?)-(?P<arch>x64|arm64)\.tar\.gz$",
    re.IGNORECASE,
)
_CPU_ASSET_RE = re.compile(
    r"^llama-[^-]+-bin-ubuntu-(?P<arch>x64|arm64)\.tar\.gz$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LlamaCppInstallation:
    """Resolved llama.cpp binary locations and metadata."""

    server_binary: Path
    lib_dir: Path
    version: str
    source: str  # "prebuilt" | "source_build" | "existing"

    def build_env(self) -> dict[str, str]:
        """Return environment dictionary with LD_LIBRARY_PATH configured for shared libs."""
        env = os.environ.copy()
        existing = env.get("LD_LIBRARY_PATH", "")
        lib_str = str(self.lib_dir)
        env["LD_LIBRARY_PATH"] = f"{lib_str}:{existing}" if existing else lib_str
        return env


def _parse_ver_tuple(ver: str) -> tuple[int, ...]:
    parts = [int(p) for p in re.findall(r"\d+", ver)]
    return tuple(parts) if parts else (0, 0)


def select_release_assets(
    assets: list[dict[str, Any]],
    cuda_version: Optional[str],
    arch: str = "x64",
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """Select the best official Ubuntu llama.cpp release archive (and matching cudart if present).

    Parameters
    ----------
    assets:
        GitHub release ``assets`` array.
    cuda_version:
        Driver-reported CUDA version (e.g. ``"12.8"``), or ``None`` for CPU-only.
    arch:
        ``"x64"`` or ``"arm64"``.

    Returns
    -------
    (main_asset, cudart_asset)
    """
    arch_norm = "arm64" if arch.lower() in {"arm64", "aarch64"} else "x64"

    if cuda_version:
        target_ver = _parse_ver_tuple(cuda_version)
        cuda_mains: list[tuple[tuple[int, ...], dict[str, Any]]] = []
        cuda_rts: dict[str, dict[str, Any]] = {}

        for asset in assets:
            name = str(asset.get("name", ""))
            m = _CUDA_ASSET_RE.match(name)
            if not m or m.group("arch").lower() != arch_norm:
                continue
            ver_str = m.group("cuda")
            ver_tuple = _parse_ver_tuple(ver_str)
            if m.group("prefix"):
                cuda_rts[ver_str] = asset
            else:
                cuda_mains.append((ver_tuple, asset))

        # Prefer the highest CUDA release <= driver-supported CUDA version.
        compatible = [(v, a) for v, a in cuda_mains if v <= target_ver]
        if compatible:
            compatible.sort(key=lambda item: item[0], reverse=True)
            chosen_ver, chosen_asset = compatible[0]
            chosen_ver_str = ".".join(str(x) for x in chosen_ver)
            # Match cudart with exact string or parsed tuple equality
            cudart = cuda_rts.get(chosen_ver_str)
            if cudart is None:
                for k, v in cuda_rts.items():
                    if _parse_ver_tuple(k) == chosen_ver:
                        cudart = v
                        break
            return (chosen_asset, cudart)

        # Fallback: same major CUDA version if minor version differs slightly.
        same_major = [(v, a) for v, a in cuda_mains if v and target_ver and v[0] == target_ver[0]]
        if same_major:
            same_major.sort(key=lambda item: item[0])
            chosen_ver, chosen_asset = same_major[0]
            cudart = next((v for k, v in cuda_rts.items() if _parse_ver_tuple(k) == chosen_ver), None)
            return (chosen_asset, cudart)

    # CPU-only fallback
    for asset in assets:
        name = str(asset.get("name", ""))
        m = _CPU_ASSET_RE.match(name)
        if m and m.group("arch").lower() == arch_norm:
            return (asset, None)

    return (None, None)


def _find_llama_server(root: Path) -> Optional[Path]:
    if not root.exists():
        return None
    for candidate in root.rglob("llama-server"):
        if candidate.is_file():
            return candidate
    return None


def _verify_binary(server_bin: Path) -> Optional[str]:
    env = os.environ.copy()
    lib_dir = str(server_bin.parent)
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    try:
        server_bin.chmod(server_bin.stat().st_mode | 0o111)
        proc = subprocess.run(
            [str(server_bin), "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            env=env,
            check=False,
        )
        if proc.returncode == 0:
            combined = (proc.stdout + "\n" + proc.stderr).strip()
            return combined.splitlines()[0] if combined else "ok"
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _download_file(url: str, dest: Path) -> None:
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            member_path = (dest_dir / member.name).resolve()
            if not str(member_path).startswith(str(dest_resolved)):
                raise ValueError(f"Unsafe path in tar archive: {member.name}")
        tf.extractall(dest_dir)


def _build_from_source(
    install_dir: Path,
    use_cuda: bool,
    compute_capability: Optional[str] = None,
    status_callback: Optional[Callable[[str], None]] = None,
) -> LlamaCppInstallation:
    src_dir = install_dir / "llama.cpp-src"
    build_dir = src_dir / "build"

    if status_callback:
        status_callback("Fallback: cloning official ggml-org/llama.cpp and building with CMake...")

    if src_dir.exists():
        shutil.rmtree(src_dir)

    subprocess.run(
        ["git", "clone", "--depth", "1", LLAMA_CPP_REPO_URL, str(src_dir)],
        check=True,
    )

    cmake_args = [
        "cmake",
        "-B",
        str(build_dir),
        "-S",
        str(src_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_NATIVE=ON",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_SERVER=ON",
    ]
    if use_cuda:
        cmake_args.extend(["-DGGML_CUDA=ON", "-DGGML_CUDA_F16=ON"])
        if compute_capability and re.match(r"^\d+\.\d+$", compute_capability):
            arch_code = compute_capability.replace(".", "")
            cmake_args.append(f"-DCMAKE_CUDA_ARCHITECTURES={arch_code}")
            if status_callback:
                status_callback(f"Targeting GPU architecture SM_{arch_code} for faster build...")

    subprocess.run(cmake_args, check=True)
    jobs = str(max(2, os.cpu_count() or 2))
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "llama-server", "-j", jobs],
        check=True,
    )

    server_bin = _find_llama_server(build_dir)
    if not server_bin:
        raise RuntimeError("llama-server binary not found after source build.")

    ver = _verify_binary(server_bin)
    if not ver:
        raise RuntimeError("Source-built llama-server failed `--version` check.")

    return LlamaCppInstallation(
        server_binary=server_bin,
        lib_dir=server_bin.parent,
        version=ver,
        source="source_build",
    )


def build_cache_key(hw: HardwareSpec) -> str:
    """Construct a hardware/CUDA-scoped cache key (e.g. 'cu130_sm80_x64' or 'cpu_x64')."""
    machine = platform.machine().lower()
    arch = "arm64" if machine in {"arm64", "aarch64"} else "x64"
    if hw.gpu_count > 0 and hw.cuda_version:
        cu_tag = "cu" + hw.cuda_version.replace(".", "")
        sm_tag = f"sm{hw.compute_capability.replace('.', '')}" if hw.compute_capability else "smany"
        return f"{cu_tag}_{sm_tag}_{arch}"
    return f"cpu_{arch}"


def _drive_cache_usable(drive_cache_dir: Optional[str | Path]) -> bool:
    if not drive_cache_dir:
        return False
    p = Path(drive_cache_dir)
    if str(p).startswith("/content/drive/MyDrive"):
        return Path("/content/drive/MyDrive").exists()
    return p.exists() or p.parent.exists()


def _save_binary_dir_to_drive(
    server_bin: Path,
    drive_cache_dir: Path,
    cache_key: str,
    status_callback: Optional[Callable[[str], None]] = None,
) -> None:
    target = drive_cache_dir / cache_key
    target.mkdir(parents=True, exist_ok=True)
    src_dir = server_bin.parent
    for item in src_dir.iterdir():
        if item.is_file() and (item.name == "llama-server" or ".so" in item.name):
            shutil.copy2(item, target / item.name)
    if status_callback:
        status_callback(f"Saved llama.cpp binary cache to Drive ({target})")


def _restore_binary_from_drive(
    drive_cache_dir: Path,
    cache_key: str,
    local_root: Path,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Optional[LlamaCppInstallation]:
    cached = drive_cache_dir / cache_key
    cached_bin = cached / "llama-server"
    if not cached_bin.is_file():
        return None
    dest = local_root / f"cached-{cache_key}"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(cached, dest)
    local_bin = dest / "llama-server"
    ver = _verify_binary(local_bin)
    if ver:
        if status_callback:
            status_callback(f"⚡ Restored llama-server from Drive cache [{cache_key}] ({ver})")
        return LlamaCppInstallation(
            server_binary=local_bin,
            lib_dir=local_bin.parent,
            version=ver,
            source="drive_cache",
        )
    return None


def ensure_llama_cpp(
    hw: HardwareSpec,
    install_dir: str | Path = "/content/llama_bin",
    drive_cache_dir: Optional[str | Path] = None,
    allow_source_fallback: bool = True,
    force_reinstall: bool = False,
    status_callback: Optional[Callable[[str], None]] = None,
) -> LlamaCppInstallation:
    """Ensure a working official llama.cpp `llama-server` binary is ready (with Drive arch cache)."""
    root = Path(install_dir)
    root.mkdir(parents=True, exist_ok=True)
    cache_key = build_cache_key(hw)
    drive_ok = _drive_cache_usable(drive_cache_dir)

    if not force_reinstall:
        existing = _find_llama_server(root)
        if existing:
            ver = _verify_binary(existing)
            if ver:
                if status_callback:
                    status_callback(f"Using existing llama-server ({ver})")
                return LlamaCppInstallation(
                    server_binary=existing,
                    lib_dir=existing.parent,
                    version=ver,
                    source="existing",
                )

        if drive_ok and drive_cache_dir is not None:
            restored = _restore_binary_from_drive(Path(drive_cache_dir), cache_key, root, status_callback)
            if restored is not None:
                return restored

    machine = platform.machine().lower()
    arch = "arm64" if machine in {"arm64", "aarch64"} else "x64"
    cuda_ver = hw.cuda_version if hw.gpu_count > 0 else None

    if status_callback:
        status_callback(f"Fetching official ggml-org/llama.cpp release (CUDA={cuda_ver or 'CPU'}, arch={arch})...")

    try:
        import requests

        resp = requests.get(
            LLAMA_CPP_RELEASES_API,
            headers={"Accept": "application/vnd.github+json"},
            timeout=20,
        )
        resp.raise_for_status()
        release_data = resp.json()
        assets = release_data.get("assets", [])
        tag = release_data.get("tag_name", "latest")

        main_asset, cudart_asset = select_release_assets(assets, cuda_version=cuda_ver, arch=arch)
        if main_asset:
            extract_dir = root / f"prebuilt-{tag}"
            if extract_dir.exists():
                shutil.rmtree(extract_dir)
            extract_dir.mkdir(parents=True, exist_ok=True)

            for asset in [a for a in (main_asset, cudart_asset) if a is not None]:
                name = asset["name"]
                url = asset["browser_download_url"]
                archive_path = root / name
                if status_callback:
                    status_callback(f"Downloading {name}...")
                _download_file(url, archive_path)
                _safe_extract_tar(archive_path, extract_dir)
                archive_path.unlink(missing_ok=True)

            server_bin = _find_llama_server(extract_dir)
            if server_bin:
                # Flatten shared libraries next to server_bin if extracted in sibling folder
                for so_file in extract_dir.rglob("*.so*"):
                    if so_file.parent != server_bin.parent and so_file.is_file():
                        dest_so = server_bin.parent / so_file.name
                        if not dest_so.exists():
                            shutil.copy2(so_file, dest_so)

                ver = _verify_binary(server_bin)
                if ver:
                    if status_callback:
                        status_callback(f"Installed official prebuilt llama-server ({tag}: {ver})")
                    if drive_ok and drive_cache_dir is not None:
                        _save_binary_dir_to_drive(server_bin, Path(drive_cache_dir), cache_key, status_callback)
                    return LlamaCppInstallation(
                        server_binary=server_bin,
                        lib_dir=server_bin.parent,
                        version=f"{tag} ({ver})",
                        source="prebuilt",
                    )
                if status_callback:
                    status_callback("Prebuilt binary could not run in this container; trying fallback...")
        else:
            if status_callback:
                status_callback("No matching Ubuntu prebuilt asset found in latest release.")
    except (Exception, urllib.error.URLError, tarfile.TarError, OSError, ValueError) as exc:
        if status_callback:
            status_callback(f"Prebuilt download failed ({exc}); checking fallback...")

    if allow_source_fallback:
        built = _build_from_source(
            root,
            use_cuda=(hw.gpu_count > 0),
            compute_capability=hw.compute_capability,
            status_callback=status_callback,
        )
        if drive_ok and drive_cache_dir is not None:
            _save_binary_dir_to_drive(built.server_binary, Path(drive_cache_dir), cache_key, status_callback)
        return built

    raise RuntimeError(
        "Failed to install prebuilt llama.cpp and source fallback is disabled."
    )
