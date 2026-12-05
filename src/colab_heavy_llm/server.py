"""Localhost-only llama-server process lifecycle manager."""

from __future__ import annotations

import collections
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Deque, Optional

from .installer import LlamaCppInstallation
from .planner import LaunchPlan


class LlamaServerManager:
    """Manages a single local `llama-server` process bound strictly to 127.0.0.1."""

    def __init__(self, log_dir: str | Path = "/content/logs") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._proc: Optional[subprocess.Popen[str]] = None
        self._log_thread: Optional[threading.Thread] = None
        self._log_buffer: Deque[str] = collections.deque(maxlen=400)
        self._lock = threading.Lock()
        self.port: int = 8080
        self.current_model_label: str = ""
        self.log_file_path: Path = self.log_dir / "llama_server.log"

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def get_recent_logs(self, lines: int = 60) -> str:
        with self._lock:
            tail = list(self._log_buffer)[-lines:]
        return "\n".join(tail)

    def _stream_logs(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        with self.log_file_path.open("w", encoding="utf-8", errors="replace") as fh:
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\n")
                fh.write(line + "\n")
                fh.flush()
                with self._lock:
                    self._log_buffer.append(line)

    def stop(self, timeout: float = 10.0) -> None:
        """Gracefully terminate the running llama-server process."""
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        self._proc = None

    def start(
        self,
        installation: LlamaCppInstallation,
        plan: LaunchPlan,
        model_label: str = "",
        startup_timeout: float = 900.0,
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Start `llama-server` and wait until `/health` reports ready.

        Large 100-180 GB models can take several minutes to mmap and transfer layers to VRAM/RAM,
        so `startup_timeout` defaults to 900 seconds.
        """
        if not plan.can_launch:
            raise ValueError(f"Launch plan blocked: {plan.summary}")

        self.stop()
        with self._lock:
            self._log_buffer.clear()

        # Extract port from planned args
        args = list(plan.server_args)
        if "--port" in args:
            idx = args.index("--port")
            if idx + 1 < len(args):
                self.port = int(args[idx + 1])

        cmd = [str(installation.server_binary), *args]
        self.current_model_label = model_label

        if status_callback:
            status_callback(f"Launching llama-server on {self.base_url} ({plan.badge} {plan.label})...")

        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=installation.build_env(),
        )
        self._log_thread = threading.Thread(target=self._stream_logs, args=(self._proc,), daemon=True)
        self._log_thread.start()

        deadline = time.monotonic() + startup_timeout
        start_ts = time.monotonic()
        last_report = 0.0

        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                recent = self.get_recent_logs(40)
                raise RuntimeError(
                    f"llama-server exited prematurely with code {self._proc.returncode}.\n"
                    f"--- Recent logs ---\n{recent}"
                )

            try:
                import requests

                resp = requests.get(f"{self.base_url}/health", timeout=2.0)
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("status") == "ok":
                        elapsed = time.monotonic() - start_ts
                        if status_callback:
                            status_callback(f"Server ready on {self.base_url} (loaded in {elapsed:.1f}s)")
                        return self.base_url
            except Exception:  # noqa: BLE001
                pass

            now = time.monotonic()
            if status_callback and (now - last_report) >= 5.0:
                last_report = now
                elapsed = int(now - start_ts)
                last_line = ""
                with self._lock:
                    if self._log_buffer:
                        last_line = self._log_buffer[-1][:120]
                status_callback(f"Loading model ({elapsed}s)... {last_line}")

            time.sleep(1.0)

        self.stop()
        raise TimeoutError(
            f"llama-server did not become ready within {startup_timeout:.0f}s.\n"
            f"--- Recent logs ---\n{self.get_recent_logs(40)}"
        )

    def health(self) -> dict[str, str]:
        if not self.is_running:
            return {"status": "stopped"}
        try:
            import requests

            resp = requests.get(f"{self.base_url}/health", timeout=2.0)
            return resp.json()
        except Exception:  # noqa: BLE001
            return {"status": "loading_or_unreachable"}
