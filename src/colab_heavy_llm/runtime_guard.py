"""Lightweight Colab Compute Unit (CU) estimator, CSV ledger, and idle Auto-Stop guard."""

from __future__ import annotations

import csv
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from .hardware import HardwareSpec


def estimate_cu_per_hour(hw: HardwareSpec) -> float:
    """Return approximate Google Colab Compute Units burned per hour for this runtime."""
    if hw.gpu_count == 0 or hw.gpu_vram_gb <= 0:
        return 0.1 if hw.ram_total_gb >= 40 else 0.05

    name = hw.gpu_name.lower()
    if "h100" in name:
        return 18.0
    if "b200" in name or "rtx pro 6000" in name:
        return 18.0
    if "a100" in name:
        return 7.5 if hw.gpu_vram_gb >= 60 else 5.4
    if "l4" in name:
        return 1.9
    if "v100" in name:
        return 5.0
    if "t4" in name:
        return 1.2
    return 2.0


def unassign_colab_runtime() -> bool:
    """Release the active Google Colab runtime to immediately stop CU billing."""
    try:
        from google.colab import runtime  # type: ignore

        runtime.unassign()
        return True
    except Exception:  # noqa: BLE001 - outside Colab or older colab helper
        return False


class SessionCostTracker:
    """Tracks elapsed runtime duration and approximate CU consumption for the current session."""

    def __init__(
        self,
        hw: HardwareSpec,
        ledger_path: Optional[str | Path] = None,
        mirror_ledger_path: Optional[str | Path] = None,
        started_at: Optional[float] = None,
    ) -> None:
        self.hw = hw
        self.cu_per_hour = estimate_cu_per_hour(hw)
        self.started_at = started_at if started_at is not None else time.monotonic()
        self.started_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.ledger_path = Path(ledger_path) if ledger_path else None
        self.mirror_ledger_path = Path(mirror_ledger_path) if mirror_ledger_path else None

    @property
    def elapsed_minutes(self) -> float:
        return max(0.0, (time.monotonic() - self.started_at) / 60.0)

    @property
    def estimated_cu(self) -> float:
        return round((self.elapsed_minutes / 60.0) * self.cu_per_hour, 2)

    def format_inline(self) -> str:
        return f"⏱ {self.elapsed_minutes:.0f}m (~{self.estimated_cu:.2f} CU @ {self.cu_per_hour:.1f}/h)"

    def record_checkpoint(self, model_label: str = "", note: str = "session") -> None:
        """Append a lightweight CSV row to local and (if mounted) Drive CU ledger."""
        row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "session_start_utc": self.started_iso,
            "runtime_profile": self.hw.profile_label,
            "cu_per_hour": f"{self.cu_per_hour:.2f}",
            "elapsed_min": f"{self.elapsed_minutes:.1f}",
            "estimated_cu": f"{self.estimated_cu:.2f}",
            "model": model_label,
            "note": note,
        }
        fieldnames = list(row.keys())
        for target in (self.ledger_path, self.mirror_ledger_path):
            if target is None:
                continue
            if str(target).startswith("/content/drive/MyDrive") and not Path("/content/drive/MyDrive").exists():
                continue
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                write_header = not target.exists() or target.stat().st_size == 0
                with target.open("a", encoding="utf-8", newline="") as fh:
                    writer = csv.DictWriter(fh, fieldnames=fieldnames)
                    if write_header:
                        writer.writeheader()
                    writer.writerow(row)
            except OSError:
                pass


class IdleAutoStopper:
    """Background watchdog that safely stops the server and unassigns Colab after N idle minutes."""

    def __init__(
        self,
        on_trigger: Callable[[], None],
        check_interval_sec: float = 15.0,
        unassign_runtime: bool = True,
    ) -> None:
        self._on_trigger = on_trigger
        self._check_interval_sec = max(0.05, float(check_interval_sec))
        self._unassign_runtime = unassign_runtime
        self._timeout_sec: float = 0.0  # 0 = disabled
        self._last_activity = time.monotonic()
        self._busy = False
        self._triggered = False
        self._stop_flag = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    def set_timeout_minutes(self, minutes: float) -> None:
        """Configure idle timeout in minutes (0 disables Auto-Stop)."""
        with self._lock:
            self._timeout_sec = max(0.0, float(minutes) * 60.0)
            self._last_activity = time.monotonic()
            self._triggered = False

        if self._timeout_sec > 0 and (self._thread is None or not self._thread.is_alive()):
            self._stop_flag.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def touch(self) -> None:
        with self._lock:
            self._last_activity = time.monotonic()

    def set_busy(self, busy: bool) -> None:
        with self._lock:
            self._busy = busy
            self._last_activity = time.monotonic()

    def stop(self) -> None:
        self._stop_flag.set()

    @property
    def triggered(self) -> bool:
        with self._lock:
            return self._triggered

    def _loop(self) -> None:
        while not self._stop_flag.is_set():
            time.sleep(self._check_interval_sec)
            should_fire = False
            with self._lock:
                if self._timeout_sec > 0 and not self._busy and not self._triggered:
                    if (time.monotonic() - self._last_activity) >= self._timeout_sec:
                        self._triggered = True
                        should_fire = True
            if should_fire:
                try:
                    self._on_trigger()
                finally:
                    if self._unassign_runtime:
                        unassign_colab_runtime()
                return
