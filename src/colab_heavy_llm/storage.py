"""Persistent auto-saving of conversations (Markdown + JSON) with optional Google Drive mirroring."""

from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def _slugify(value: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
    return (slug or "session")[:max_len]


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


class ConversationStore:
    """Saves every turn automatically to local disk and optionally mirrors to Google Drive."""

    def __init__(
        self,
        local_dir: str | Path = "/content/outputs",
        drive_mirror_dir: Optional[str | Path] = "/content/drive/MyDrive/colab_heavy_llm_outputs",
        model_label: str = "model",
        session_id: Optional[str] = None,
    ) -> None:
        self.local_dir = Path(local_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.drive_mirror_dir = Path(drive_mirror_dir) if drive_mirror_dir else None
        self.model_label = model_label
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.session_id = session_id or f"{ts}_{_slugify(model_label)}"

    @property
    def json_path(self) -> Path:
        return self.local_dir / f"{self.session_id}.json"

    @property
    def markdown_path(self) -> Path:
        return self.local_dir / f"{self.session_id}.md"

    @property
    def drive_available(self) -> bool:
        if self.drive_mirror_dir is None:
            return False
        # Only mirror when the Drive root is genuinely mounted (avoid writing into an unmounted /content/drive)
        drive_root = Path("/content/drive/MyDrive")
        if str(self.drive_mirror_dir).startswith("/content/drive/MyDrive"):
            return drive_root.exists()
        return self.drive_mirror_dir.parent.exists()

    def render_markdown(
        self,
        turns: list[dict[str, Any]],
        metadata: dict[str, Any],
    ) -> str:
        """Render the full conversation log as clean, readable Markdown."""
        lines = [
            f"# {metadata.get('model_label', self.model_label)}",
            "",
            f"- **Session ID**: `{self.session_id}`",
            f"- **Updated (UTC)**: {metadata.get('updated_at', '')}",
            f"- **Runtime**: `{metadata.get('hardware_profile', 'unknown')}`",
            f"- **Quantization / Tier**: `{metadata.get('quant_name', '')}` ({metadata.get('fit_tier', '')})",
            "",
            "---",
            "",
        ]

        for idx, turn in enumerate(turns, start=1):
            ts = turn.get("timestamp", "")
            lines.append(f"## Turn {idx} ({ts})")
            lines.append("")
            lines.append("### User")
            lines.append("")
            lines.append(turn.get("user", "").strip())
            lines.append("")

            sources = turn.get("sources") or []
            if sources:
                lines.append("<details>")
                lines.append(f"<summary>Web Search Sources ({len(sources)})</summary>")
                lines.append("")
                for s in sources:
                    title = s.get("title") or s.get("url", "")
                    url = s.get("url", "")
                    lines.append(f"- [{title}]({url})")
                lines.append("")
                lines.append("</details>")
                lines.append("")

            reasoning = (turn.get("reasoning") or "").strip()
            if reasoning:
                lines.append("<details>")
                lines.append("<summary>Reasoning / Thinking Process</summary>")
                lines.append("")
                lines.append(reasoning)
                lines.append("")
                lines.append("</details>")
                lines.append("")

            lines.append("### Assistant")
            lines.append("")
            lines.append((turn.get("assistant") or "").strip())
            lines.append("")

            stats = turn.get("stats") or {}
            if stats:
                stat_parts = []
                if "elapsed_sec" in stats:
                    stat_parts.append(f"elapsed: {stats['elapsed_sec']:.1f}s")
                if stats.get("prompt_tok_per_sec"):
                    stat_parts.append(f"prefill: {stats['prompt_tok_per_sec']:.1f} tok/s")
                if stats.get("gen_tok_per_sec"):
                    stat_parts.append(f"decode: {stats['gen_tok_per_sec']:.2f} tok/s")
                if stats.get("completion_tokens"):
                    stat_parts.append(f"tokens: {stats['completion_tokens']}")
                if stat_parts:
                    lines.append(f"> _{' | '.join(stat_parts)}_")
                    lines.append("")

            lines.append("---")
            lines.append("")

        return "\n".join(lines)

    def save(
        self,
        turns: list[dict[str, Any]],
        metadata: Optional[dict[str, Any]] = None,
        mirror_to_drive: bool = True,
    ) -> dict[str, str]:
        """Persist conversation turns to JSON and Markdown, optionally mirroring to Drive."""
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        meta = dict(metadata or {})
        meta.setdefault("model_label", self.model_label)
        meta["session_id"] = self.session_id
        meta["updated_at"] = now_iso

        payload = {
            "metadata": meta,
            "turns": turns,
        }
        json_text = json.dumps(payload, ensure_ascii=False, indent=2)
        md_text = self.render_markdown(turns, meta)

        _atomic_write_text(self.json_path, json_text)
        _atomic_write_text(self.markdown_path, md_text)

        saved_paths = {
            "local_json": str(self.json_path),
            "local_md": str(self.markdown_path),
        }

        if mirror_to_drive and self.drive_available and self.drive_mirror_dir is not None:
            self.drive_mirror_dir.mkdir(parents=True, exist_ok=True)
            drive_json = self.drive_mirror_dir / self.json_path.name
            drive_md = self.drive_mirror_dir / self.markdown_path.name
            shutil.copy2(self.json_path, drive_json)
            shutil.copy2(self.markdown_path, drive_md)
            saved_paths["drive_json"] = str(drive_json)
            saved_paths["drive_md"] = str(drive_md)

        return saved_paths

    @classmethod
    def load_session(cls, json_path: str | Path) -> dict[str, Any]:
        """Load a previously saved JSON session file."""
        return json.loads(Path(json_path).read_text(encoding="utf-8"))
