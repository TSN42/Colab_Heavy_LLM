"""Hugging Face GGUF repository search, shard grouping, and targeted download."""

from __future__ import annotations

import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import unquote, urlparse

DEFAULT_REPO_ID = "unsloth/Qwen3.8-Flash-Next-GGUF"
DEFAULT_MODEL_TARGET = "unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL"

# Curated high-capability open-weight GGUF repositories suited for A100 80GB/40GB + High-RAM.
# Users can search ANY GGUF repository on Hugging Face in addition to these presets.
CURATED_PRESETS: list[dict[str, str]] = [
    {
        "repo_id": "unsloth/Qwen3.8-Flash-Next-GGUF",
        "category": "Default / Frontier MoE",
        "note": "180B total (125B MoE + 51B RAM-offloadable N-gram, ~6B active). Ideal on A100 80GB High-RAM (UD-Q4_K_XL ~95GB or Q8 ~188GB).",
    },
    {
        "repo_id": "unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
        "category": "Frontier MoE",
        "note": "Large sparse MoE reasoning model; shines with A100 + High-RAM hybrid offload.",
    },
    {
        "repo_id": "unsloth/GLM-5.3-Flash-GGUF",
        "category": "Frontier MoE",
        "note": "Strong coding & agentic MoE model (MIT); great fit for 80GB High-RAM hybrid.",
    },
    {
        "repo_id": "unsloth/MiniMax-M3.1-Flash-GGUF",
        "category": "Frontier MoE",
        "note": "Long-context MoE model with strong reasoning and tool use.",
    },
    {
        "repo_id": "unsloth/Qwen3.8-27B-GGUF",
        "category": "High-Speed Dense",
        "note": "Fits fully in A100 40GB/80GB VRAM even at high precision (Q8_0 / Q6_K).",
    },
    {
        "repo_id": "unsloth/Qwen3.6-35B-A3B-GGUF",
        "category": "Fast MoE",
        "note": "35B total / 3B active MoE; fast even on 40GB or L4/T4 runtimes.",
    },
    {
        "repo_id": "unsloth/DeepSeek-R1-0528-GGUF",
        "category": "Ultra-Large MoE",
        "note": "671B MoE reasoning legend; UD-IQ1/IQ2 dynamic quants push A100 80GB High-RAM to the limit.",
    },
]

_SHARD_RE = re.compile(r"^(?P<base>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
_QUANT_RE = re.compile(
    r"(?:^|[-_/\.])(?P<quant>"
    r"(?:UD-)?(?:I?Q\d+(?:_[A-Z0-9]+)*)"
    r"|(?:BF16|F16|F32|FP16|MXFP4(?:_MOE)?)"
    r")(?=$|[-_/\.])",
    re.IGNORECASE,
)
_MOE_HINT_RE = re.compile(
    r"(?:\bmoe\b|mixtral|deepseek[-_ ]?(?:v[234]|r1)|qwen\d*(?:\.\d+)?[-_ ]?(?:\d+b[-_ ]?a\d+b|235b|480b|flash)"
    r"|glm[-_ ]?(?:4\.5|4\.6|5)|minimax[-_ ]?m|kimi[-_ ]?k|gpt[-_ ]?oss|a\d+b\b|flash)",
    re.IGNORECASE,
)
_AUX_DIR_NAMES = frozenset({"mtp", "mmproj", "draft", "lora", "adapter", "adapters", "imatrix", "projector", "vocab"})
_AUX_FILE_RE = re.compile(
    r"(?:^|[-_.])(?:mmproj|imatrix|mtp|draft|lora|adapter|projector|vocab|tokenizer)(?:[-_.]|$)",
    re.IGNORECASE,
)

# Higher score = higher fidelity quantization (used for sorting / recommendations).
_QUANT_QUALITY_ORDER: list[tuple[str, int]] = [
    ("F32", 100),
    ("BF16", 96),
    ("F16", 95),
    ("FP16", 95),
    ("Q8_0", 90),
    ("UD-Q8_K_XL", 88),
    ("Q6_K_L", 84),
    ("UD-Q6_K_XL", 83),
    ("Q6_K", 82),
    ("Q5_K_L", 78),
    ("UD-Q5_K_XL", 77),
    ("Q5_K_M", 75),
    ("Q5_K_S", 72),
    ("Q5_0", 70),
    ("UD-Q4_K_XL", 68),
    ("Q4_K_L", 67),
    ("Q4_K_M", 65),
    ("IQ4_NL", 63),
    ("Q4_K_S", 62),
    ("Q4_0", 60),
    ("IQ4_XS", 58),
    ("MXFP4_MOE", 57),
    ("MXFP4", 56),
    ("UD-Q3_K_XL", 54),
    ("Q3_K_L", 52),
    ("Q3_K_M", 50),
    ("IQ3_M", 48),
    ("Q3_K_S", 46),
    ("IQ3_S", 44),
    ("IQ3_XS", 42),
    ("IQ3_XXS", 40),
    ("UD-Q2_K_XL", 38),
    ("Q2_K_L", 36),
    ("Q2_K", 34),
    ("IQ2_M", 32),
    ("IQ2_S", 30),
    ("IQ2_XS", 28),
    ("IQ2_XXS", 25),
    ("UD-IQ1_M", 22),
    ("IQ1_M", 20),
    ("UD-IQ1_S", 18),
    ("IQ1_S", 15),
]


@dataclass(frozen=True)
class HFModelSummary:
    """Lightweight search result item from Hugging Face Hub."""

    repo_id: str
    author: str
    downloads: int
    likes: int
    last_modified: str
    tags: tuple[str, ...] = ()
    gated: bool = False
    is_moe_hint: bool = False
    note: str = ""


@dataclass(frozen=True)
class GGUFVariant:
    """A logical GGUF quantization variant (single file or grouped multi-shard set)."""

    repo_id: str
    quant_name: str
    files: tuple[str, ...]
    total_bytes: int
    is_moe_hint: bool = False
    is_dynamic_quant: bool = False
    quality_score: int = 50
    expected_shards: int = 1
    complete: bool = True

    @property
    def total_gb(self) -> float:
        return round(self.total_bytes / (1024**3), 2)

    @property
    def shard_count(self) -> int:
        return len(self.files)

    @property
    def primary_file(self) -> str:
        """Path of the first shard (passed to `llama-server -m`)."""
        return self.files[0]


@dataclass(frozen=True)
class RepoInspection:
    """Full GGUF inspection result for a Hugging Face repository."""

    repo_id: str
    variants: tuple[GGUFVariant, ...]
    mmproj_files: tuple[str, ...] = ()
    auxiliary_files: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    is_moe_hint: bool = False
    gated: bool = False
    gguf_metadata: dict[str, Any] = field(default_factory=dict)


def detect_moe_hint(repo_id: str, tags: tuple[str, ...] = (), filenames: tuple[str, ...] = ()) -> bool:
    """Heuristically detect whether a model is likely Mixture-of-Experts."""
    haystack = " ".join([repo_id, *tags, *filenames])
    return bool(_MOE_HINT_RE.search(haystack))


def score_quant_name(quant_name: str) -> int:
    """Assign a comparable quality score to a quantization name."""
    upper = quant_name.upper()
    for token, score in _QUANT_QUALITY_ORDER:
        if upper == token:
            return score
    for token, score in _QUANT_QUALITY_ORDER:
        if token in upper:
            return score
    return 45


def extract_quant_name(path: str) -> str:
    """Extract a clean quantization label (e.g. 'UD-Q2_K_XL', 'Q4_K_M') from a GGUF file path."""
    parts = Path(path).parts
    # Prefer parent directory name when Unsloth/HF organizes shards inside e.g. `UD-Q2_K_XL/*.gguf`
    if len(parts) >= 2:
        dir_match = _QUANT_RE.search(parts[-2])
        if dir_match:
            return dir_match.group("quant").upper()

    stem = Path(path).name
    shard_match = _SHARD_RE.match(stem)
    clean_name = shard_match.group("base") if shard_match else Path(stem).stem

    matches = list(_QUANT_RE.finditer(clean_name))
    if matches:
        return matches[-1].group("quant").upper()
    return clean_name


def classify_auxiliary_gguf(rfilename: str) -> Optional[str]:
    """Return auxiliary category ('mmproj', 'mtp', 'aux') if file is not a standalone base LLM, else None."""
    p = Path(rfilename)
    lower_name = p.name.lower()
    parent_parts = [part.lower() for part in p.parts[:-1]]

    if "mmproj" in lower_name or "mmproj" in parent_parts:
        return "mmproj"
    if "mtp" in parent_parts or re.search(r"(?:^|[-_.])mtp(?:[-_.]|$)", lower_name):
        return "mtp"
    if any(part in _AUX_DIR_NAMES for part in parent_parts):
        return "aux"
    if _AUX_FILE_RE.search(p.stem.lower()):
        return "aux"
    return None


def group_gguf_files(
    repo_id: str,
    file_entries: list[tuple[str, int]],
    tags: tuple[str, ...] = (),
) -> tuple[list[GGUFVariant], list[str]]:
    """Group GGUF files (including multi-part shards) into logical quantization variants.

    Auxiliary GGUF files such as `mmproj-*`, `MTP/mtp-*`, `imatrix*`, `draft-*`, and `lora-*`
    are excluded from standalone model variants so they are never selected as the base model.

    Parameters
    ----------
    repo_id:
        Hugging Face repository id (e.g. ``unsloth/GLM-5.3-Flash-GGUF``).
    file_entries:
        Sequence of ``(rfilename, size_bytes)`` pairs.
    tags:
        Repository tags from HF Hub.

    Returns
    -------
    (variants, mmproj_files)
    """
    mmproj_files: list[str] = []
    grouped: dict[str, dict[str, Any]] = {}

    for rfilename, size_bytes in sorted(file_entries, key=lambda x: x[0]):
        lower_name = Path(rfilename).name.lower()
        if not lower_name.endswith(".gguf"):
            continue
        aux_kind = classify_auxiliary_gguf(rfilename)
        if aux_kind is not None:
            if aux_kind == "mmproj":
                mmproj_files.append(rfilename)
            continue

        shard_match = _SHARD_RE.match(rfilename)
        if shard_match:
            group_key = shard_match.group("base")
            expected_shards = int(shard_match.group("total"))
        else:
            group_key = rfilename
            expected_shards = 1

        quant_name = extract_quant_name(rfilename)
        entry = grouped.setdefault(
            group_key,
            {
                "quant_name": quant_name,
                "files": [],
                "total_bytes": 0,
                "expected_shards": expected_shards,
            },
        )
        entry["files"].append(rfilename)
        entry["total_bytes"] += max(0, int(size_bytes or 0))
        entry["expected_shards"] = max(entry["expected_shards"], expected_shards)

    all_names = tuple(f for f, _ in file_entries)
    is_moe = detect_moe_hint(repo_id, tags=tags, filenames=all_names)

    # Disambiguate colliding quant names (e.g. two different sub-variants with same quant token)
    quant_counts: dict[str, int] = {}
    for item in grouped.values():
        q = item["quant_name"]
        quant_counts[q] = quant_counts.get(q, 0) + 1

    variants: list[GGUFVariant] = []
    for group_key, item in grouped.items():
        q_name = item["quant_name"]
        if quant_counts[q_name] > 1:
            # Append parent folder or filename hint to keep label unique
            hint = Path(group_key).parent.name or Path(group_key).stem
            if hint and hint.upper() != q_name:
                q_name = f"{q_name} ({hint})"

        files_sorted = tuple(sorted(item["files"]))
        variants.append(
            GGUFVariant(
                repo_id=repo_id,
                quant_name=q_name,
                files=files_sorted,
                total_bytes=item["total_bytes"],
                is_moe_hint=is_moe,
                is_dynamic_quant=q_name.upper().startswith("UD-"),
                quality_score=score_quant_name(item["quant_name"]),
                expected_shards=item["expected_shards"],
                complete=len(files_sorted) == item["expected_shards"],
            )
        )

    # Sort highest fidelity / largest size first so top capability variants are immediately visible.
    variants.sort(key=lambda v: (v.quality_score, v.total_bytes), reverse=True)
    return variants, sorted(mmproj_files)


def _get_hf_api(token: Optional[str] = None) -> Any:
    from huggingface_hub import HfApi  # lazy import so pure logic stays lightweight

    resolved_token = token or os.environ.get("HF_TOKEN") or None
    return HfApi(token=resolved_token)


def search_gguf_models(
    query: str = "",
    author: str = "",
    sort: str = "downloads",
    limit: int = 20,
    token: Optional[str] = None,
) -> list[HFModelSummary]:
    """Search Hugging Face Hub for GGUF repositories."""
    api = _get_hf_api(token=token)

    sort_key = sort if sort in {"downloads", "likes", "lastModified", "trendingScore"} else "downloads"
    kwargs: dict[str, Any] = {
        "filter": "gguf",
        "sort": sort_key,
        "direction": -1,
        "limit": max(1, min(limit, 50)),
    }
    if query.strip():
        kwargs["search"] = query.strip()
    if author.strip():
        kwargs["author"] = author.strip()

    models = api.list_models(**kwargs)
    results: list[HFModelSummary] = []
    for m in models:
        repo_id = getattr(m, "id", "")
        if not repo_id:
            continue
        tags = tuple(getattr(m, "tags", None) or ())
        last_mod = getattr(m, "last_modified", None) or getattr(m, "lastModified", None)
        last_mod_str = last_mod.strftime("%Y-%m-%d") if hasattr(last_mod, "strftime") else str(last_mod or "")[:10]
        results.append(
            HFModelSummary(
                repo_id=repo_id,
                author=repo_id.split("/")[0] if "/" in repo_id else "",
                downloads=int(getattr(m, "downloads", 0) or 0),
                likes=int(getattr(m, "likes", 0) or 0),
                last_modified=last_mod_str,
                tags=tags,
                gated=bool(getattr(m, "gated", False)),
                is_moe_hint=detect_moe_hint(repo_id, tags=tags),
            )
        )
    return results


@dataclass(frozen=True)
class ParsedModelTarget:
    """Normalized specification parsed from a HF URL, `repo:quant`, or `org/repo`."""

    raw: str
    repo_id: str
    kind: str  # "file" | "folder" | "quant" | "repo"
    subpath: str = ""  # relative path inside repo (for file/folder)
    quant_hint: str = ""  # quant label (for repo:quant)


def parse_model_target(spec: str) -> ParsedModelTarget:
    """Parse a Hugging Face file/folder/repo URL, `org/repo:QUANT`, or `org/repo`.

    Supported examples:
    - `https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/main/UD-Q4_K_XL/model-00001-of-00004.gguf`
    - `https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q4_K_XL/model-00001-of-00004.gguf`
    - `https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-Q4_K_XL`
    - `https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF`
    - `unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL`
    - `unsloth/Qwen3.8-Flash-Next-GGUF`
    """
    raw = spec.strip()
    if not raw:
        raise ValueError("Model target cannot be empty.")

    # Full Hugging Face URL
    if raw.startswith("http://") or raw.startswith("https://") or raw.startswith("hf.co/") or raw.startswith("huggingface.co/"):
        normalized_url = raw if "://" in raw else f"https://{raw}"
        parsed = urlparse(normalized_url)
        parts = [unquote(p) for p in parsed.path.strip("/").split("/") if p]
        if len(parts) < 2:
            raise ValueError(f"Invalid Hugging Face URL (expected org/repo): {raw}")
        repo_id = f"{parts[0]}/{parts[1]}"
        if len(parts) >= 5 and parts[2] in {"blob", "resolve", "raw"}:
            subpath = "/".join(parts[4:])
            return ParsedModelTarget(raw=raw, repo_id=repo_id, kind="file", subpath=subpath)
        if len(parts) >= 5 and parts[2] == "tree":
            subpath = "/".join(parts[4:]).strip("/")
            return ParsedModelTarget(raw=raw, repo_id=repo_id, kind="folder", subpath=subpath)
        return ParsedModelTarget(raw=raw, repo_id=repo_id, kind="repo")

    # `org/repo:QUANT` or `org/repo/path/to/file.gguf`
    if ":" in raw:
        repo_part, quant_part = raw.split(":", 1)
        repo_id = repo_part.strip().strip("/")
        quant_hint = quant_part.strip()
        if "/" not in repo_id:
            raise ValueError(f"Invalid repo:quant specification: {raw}")
        if quant_hint.lower().endswith(".gguf"):
            return ParsedModelTarget(raw=raw, repo_id=repo_id, kind="file", subpath=quant_hint)
        return ParsedModelTarget(raw=raw, repo_id=repo_id, kind="quant", quant_hint=quant_hint)

    parts = [p for p in raw.strip("/").split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"Expected 'org/repo', 'org/repo:QUANT', or a Hugging Face URL. Got: {raw}")
    repo_id = f"{parts[0]}/{parts[1]}"
    if len(parts) > 2:
        subpath = "/".join(parts[2:])
        kind = "file" if subpath.lower().endswith(".gguf") else "folder"
        return ParsedModelTarget(raw=raw, repo_id=repo_id, kind=kind, subpath=subpath)

    return ParsedModelTarget(raw=raw, repo_id=repo_id, kind="repo")


def resolve_target_from_entries(
    target: ParsedModelTarget,
    file_entries: list[tuple[str, int]],
    tags: tuple[str, ...] = (),
) -> GGUFVariant:
    """Resolve a parsed target against repository `(rfilename, size_bytes)` entries with zero guesswork."""
    gguf_entries = [(f, int(s or 0)) for f, s in file_entries if f.lower().endswith(".gguf")]
    if not gguf_entries:
        raise ValueError(f"No .gguf files found in repository '{target.repo_id}'.")

    all_names = tuple(f for f, _ in gguf_entries)
    is_moe = detect_moe_hint(target.repo_id, tags=tags, filenames=all_names)

    if target.kind == "file":
        sub = target.subpath.strip("/")
        matched = [item for item in gguf_entries if item[0] == sub]
        if not matched:
            # Also allow matching by basename if user pasted only filename
            matched = [item for item in gguf_entries if Path(item[0]).name == Path(sub).name]
        if not matched:
            raise FileNotFoundError(f"File '{sub}' not found in '{target.repo_id}'.")

        chosen_path = matched[0][0]
        shard_m = _SHARD_RE.match(chosen_path)
        if shard_m:
            base = shard_m.group("base")
            expected = int(shard_m.group("total"))
            shard_files = sorted(
                [item for item in gguf_entries if (m := _SHARD_RE.match(item[0])) and m.group("base") == base],
                key=lambda x: x[0],
            )
        else:
            expected = 1
            shard_files = [matched[0]]

        q_name = extract_quant_name(chosen_path)
        return GGUFVariant(
            repo_id=target.repo_id,
            quant_name=q_name,
            files=tuple(f for f, _ in shard_files),
            total_bytes=sum(s for _, s in shard_files),
            is_moe_hint=is_moe,
            is_dynamic_quant=q_name.upper().startswith("UD-"),
            quality_score=score_quant_name(q_name),
            expected_shards=expected,
            complete=len(shard_files) == expected,
        )

    if target.kind == "folder":
        prefix = target.subpath.strip("/") + "/"
        in_folder = sorted([item for item in gguf_entries if item[0].startswith(prefix)], key=lambda x: x[0])
        if not in_folder:
            raise FileNotFoundError(f"No .gguf files found under folder '{target.subpath}' in '{target.repo_id}'.")
        # Prefer standalone model files inside the folder if aux files sit alongside them
        non_aux = [item for item in in_folder if classify_auxiliary_gguf(item[0]) is None]
        chosen = non_aux or in_folder
        q_name = extract_quant_name(chosen[0][0])
        return GGUFVariant(
            repo_id=target.repo_id,
            quant_name=q_name,
            files=tuple(f for f, _ in chosen),
            total_bytes=sum(s for _, s in chosen),
            is_moe_hint=is_moe,
            is_dynamic_quant=q_name.upper().startswith("UD-"),
            quality_score=score_quant_name(q_name),
            expected_shards=len(chosen),
            complete=True,
        )

    variants, _ = group_gguf_files(target.repo_id, gguf_entries, tags=tags)
    if not variants:
        raise ValueError(
            f"No standalone base GGUF model variants found in '{target.repo_id}' "
            "(only auxiliary files such as MTP/mmproj were present)."
        )

    if target.kind == "quant":
        hint_upper = target.quant_hint.upper()
        # 1. Exact quant_name match
        for v in variants:
            if v.quant_name.upper() == hint_upper:
                return v
        # 2. Parent folder exact match (e.g. UD-Q4_K_XL/...)
        for v in variants:
            if any(Path(f).parent.name.upper() == hint_upper for f in v.files):
                return v
        # 3. Substring match on quant_name or filename
        for v in variants:
            if hint_upper in v.quant_name.upper() or any(hint_upper in f.upper() for f in v.files):
                return v
        available = ", ".join(f"{v.quant_name} ({v.total_gb:.1f}GB)" for v in variants[:12])
        raise ValueError(
            f"Quantization '{target.quant_hint}' not found in '{target.repo_id}'. "
            f"Available variants: {available}"
        )

    # kind == "repo": return first (highest quality) — caller can also inspect all variants to pick best fit.
    return variants[0]


def resolve_model_target(
    spec: str,
    hw: Optional[Any] = None,
    token: Optional[str] = None,
) -> tuple[GGUFVariant, RepoInspection]:
    """Resolve a HF URL / `repo:quant` / `org/repo` against live Hugging Face Hub metadata."""
    target = parse_model_target(spec)
    api = _get_hf_api(token=token)
    info = api.model_info(repo_id=target.repo_id, files_metadata=True)

    siblings = getattr(info, "siblings", None) or []
    entries: list[tuple[str, int]] = []
    for sib in siblings:
        rfilename = getattr(sib, "rfilename", "")
        size = getattr(sib, "size", None)
        if size is None:
            lfs = getattr(sib, "lfs", None)
            if isinstance(lfs, dict):
                size = lfs.get("size", 0)
            elif lfs is not None:
                size = getattr(lfs, "size", 0)
        entries.append((rfilename, int(size or 0)))

    tags = tuple(getattr(info, "tags", None) or ())
    variants, mmproj_files = group_gguf_files(target.repo_id, entries, tags=tags)
    aux_files = sorted(
        f for f, _ in entries if f.lower().endswith(".gguf") and classify_auxiliary_gguf(f) not in {None, "mmproj"}
    )
    inspection = RepoInspection(
        repo_id=target.repo_id,
        variants=tuple(variants),
        mmproj_files=tuple(mmproj_files),
        auxiliary_files=tuple(aux_files),
        tags=tags,
        is_moe_hint=detect_moe_hint(target.repo_id, tags=tags, filenames=tuple(f for f, _ in entries)),
        gated=bool(getattr(info, "gated", False)),
        gguf_metadata=dict(getattr(info, "gguf", None) or {}),
    )

    if target.kind == "repo" and hw is not None and variants:
        from .planner import recommend_variants

        recs = recommend_variants(hw, variants)
        if recs["balanced"] is not None:
            return recs["balanced"][0], inspection

    variant = resolve_target_from_entries(target, entries, tags=tags)
    return variant, inspection


def inspect_gguf_repo(repo_id: str, token: Optional[str] = None) -> RepoInspection:
    """Inspect a Hugging Face repository and group its GGUF quantization variants."""
    api = _get_hf_api(token=token)
    info = api.model_info(repo_id=repo_id.strip(), files_metadata=True)

    siblings = getattr(info, "siblings", None) or []
    entries: list[tuple[str, int]] = []
    for sib in siblings:
        rfilename = getattr(sib, "rfilename", "")
        size = getattr(sib, "size", None)
        if size is None:
            lfs = getattr(sib, "lfs", None)
            if isinstance(lfs, dict):
                size = lfs.get("size", 0)
            elif lfs is not None:
                size = getattr(lfs, "size", 0)
        entries.append((rfilename, int(size or 0)))

    tags = tuple(getattr(info, "tags", None) or ())
    variants, mmproj_files = group_gguf_files(repo_id.strip(), entries, tags=tags)
    aux_files = sorted(
        f for f, _ in entries if f.lower().endswith(".gguf") and classify_auxiliary_gguf(f) not in {None, "mmproj"}
    )
    gguf_meta = dict(getattr(info, "gguf", None) or {})
    is_moe = detect_moe_hint(repo_id.strip(), tags=tags, filenames=tuple(f for f, _ in entries))
    if "architecture" in gguf_meta and "moe" in str(gguf_meta["architecture"]).lower():
        is_moe = True

    return RepoInspection(
        repo_id=repo_id.strip(),
        variants=tuple(variants),
        mmproj_files=tuple(mmproj_files),
        auxiliary_files=tuple(aux_files),
        tags=tags,
        is_moe_hint=is_moe,
        gated=bool(getattr(info, "gated", False)),
        gguf_metadata=gguf_meta,
    )


def _variant_dir(base_dir: str | Path, repo_id: str) -> Path:
    return Path(base_dir) / repo_id.replace("/", "__")


def is_drive_cache_available(drive_cache_dir: Optional[str | Path]) -> bool:
    """Return True only when the target Drive cache directory is on a mounted/existing parent."""
    if not drive_cache_dir:
        return False
    p = Path(drive_cache_dir)
    if str(p).startswith("/content/drive/MyDrive"):
        return Path("/content/drive/MyDrive").exists()
    return p.exists() or p.parent.exists()


def is_variant_cached(variant: GGUFVariant, base_dir: Optional[str | Path]) -> bool:
    """Check whether all shard files of a variant exist with non-trivial size inside `base_dir`."""
    if not base_dir:
        return False
    repo_dir = _variant_dir(base_dir, variant.repo_id)
    if not repo_dir.exists():
        return False

    total_actual = 0
    for rel in variant.files:
        fp = repo_dir / rel
        if not fp.is_file():
            return False
        size = fp.stat().st_size
        if size <= 0:
            return False
        total_actual += size

    # Guard against truncated partial downloads when HF reported expected total_bytes.
    if variant.total_bytes > 0 and total_actual < int(variant.total_bytes * 0.995):
        return False
    return True


def _copy_file_chunked(src: Path, dst: Path, chunk_size: int = 16 * 1024 * 1024) -> int:
    """Copy a large file with 16 MiB chunks to reduce FUSE syscall overhead on Google Drive."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(dst.suffix + ".part")
    copied = 0
    with src.open("rb") as fsrc, tmp_dst.open("wb") as fdst:
        while True:
            buf = fsrc.read(chunk_size)
            if not buf:
                break
            fdst.write(buf)
            copied += len(buf)
    os.replace(tmp_dst, dst)
    return copied


def copy_variant_between_dirs(
    variant: GGUFVariant,
    src_base_dir: str | Path,
    dst_base_dir: str | Path,
    max_workers: int = 4,
    label: str = "Copying",
    status_callback: Optional[Callable[[str], None]] = None,
) -> Path:
    """Parallel-copy all GGUF shard files of a variant between directories (e.g. Drive <-> local SSD)."""
    src_repo = _variant_dir(src_base_dir, variant.repo_id)
    dst_repo = _variant_dir(dst_base_dir, variant.repo_id)
    dst_repo.mkdir(parents=True, exist_ok=True)

    start_ts = time.monotonic()
    total_copied = 0
    files_to_copy: list[tuple[Path, Path]] = []

    for rel in variant.files:
        src_fp = src_repo / rel
        dst_fp = dst_repo / rel
        if not src_fp.is_file():
            raise FileNotFoundError(f"Missing cached shard: {src_fp}")
        if dst_fp.is_file() and dst_fp.stat().st_size == src_fp.stat().st_size:
            total_copied += dst_fp.stat().st_size
            continue
        files_to_copy.append((src_fp, dst_fp))

    if files_to_copy:
        workers = max(1, min(max_workers, len(files_to_copy)))
        if status_callback:
            status_callback(
                f"{label} {variant.quant_name} ({len(files_to_copy)} shard(s), parallel x{workers})..."
            )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_copy_file_chunked, src_fp, dst_fp): src_fp.name
                for src_fp, dst_fp in files_to_copy
            }
            done_count = 0
            for fut in as_completed(futures):
                total_copied += fut.result()
                done_count += 1
                elapsed = max(0.01, time.monotonic() - start_ts)
                mb_s = (total_copied / (1024**2)) / elapsed
                if status_callback:
                    status_callback(
                        f"{label} progress: {done_count}/{len(files_to_copy)} shard(s) ({mb_s:.1f} MB/s)"
                    )

    elapsed = max(0.01, time.monotonic() - start_ts)
    mb_s = (total_copied / (1024**2)) / elapsed
    primary_path = dst_repo / variant.primary_file
    if status_callback:
        status_callback(
            f"{label} complete in {elapsed:.1f}s ({mb_s:.1f} MB/s): {primary_path}"
        )
    return primary_path


def download_variant(
    variant: GGUFVariant,
    local_dir: str | Path = "/content/models",
    drive_cache_dir: Optional[str | Path] = None,
    prefer_drive_cache: bool = True,
    save_to_drive_cache: bool = False,
    token: Optional[str] = None,
    enable_hf_transfer: bool = True,
    max_workers: int = 8,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Path:
    """Ensure the chosen GGUF variant is ready locally using the fastest available source.

    Priority:
    1. Already present on local NVMe/SSD -> instant reuse (0s).
    2. Present in Google Drive cache (`prefer_drive_cache=True`) -> parallel chunked copy to local SSD.
    3. Direct high-speed parallel download from Hugging Face (`hf_xet` + `hf_transfer`, `max_workers=8`).
    """
    target_repo_dir = _variant_dir(local_dir, variant.repo_id)

    # 1. Instant local SSD reuse
    if is_variant_cached(variant, local_dir):
        primary_path = target_repo_dir / variant.primary_file
        if status_callback:
            status_callback(f"⚡ Reusing local SSD cache: {primary_path}")
        if save_to_drive_cache and is_drive_cache_available(drive_cache_dir) and not is_variant_cached(variant, drive_cache_dir):
            assert drive_cache_dir is not None
            copy_variant_between_dirs(
                variant,
                src_base_dir=local_dir,
                dst_base_dir=drive_cache_dir,
                label="Saving to Drive cache",
                status_callback=status_callback,
            )
        return primary_path

    # 2. Fast parallel restore from Google Drive cache (prepared on CPU runtime or prior session)
    if prefer_drive_cache and is_drive_cache_available(drive_cache_dir) and is_variant_cached(variant, drive_cache_dir):
        assert drive_cache_dir is not None
        if status_callback:
            status_callback(
                f"⚡ Found {variant.repo_id} [{variant.quant_name}] in Google Drive cache! Restoring to local SSD..."
            )
        return copy_variant_between_dirs(
            variant,
            src_base_dir=drive_cache_dir,
            dst_base_dir=local_dir,
            max_workers=4,
            label="Restoring from Drive",
            status_callback=status_callback,
        )

    # 3. Direct parallel HF download using Xet Storage (hf_xet) + hf_transfer
    from huggingface_hub import snapshot_download

    if enable_hf_transfer:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    # Encourage high-concurrency Xet transfers when hf_xet is installed
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

    target_repo_dir.mkdir(parents=True, exist_ok=True)
    start_ts = time.monotonic()

    if status_callback:
        status_callback(
            f"Downloading {variant.repo_id} [{variant.quant_name}] "
            f"({variant.total_gb:.2f} GB, {variant.shard_count} file(s), parallel x{max_workers})..."
        )

    resolved_token = token or os.environ.get("HF_TOKEN") or None
    snapshot_download(
        repo_id=variant.repo_id,
        allow_patterns=list(variant.files),
        local_dir=str(target_repo_dir),
        token=resolved_token,
        max_workers=max(1, int(max_workers)),
    )

    primary_path = target_repo_dir / variant.primary_file
    if not primary_path.exists():
        raise FileNotFoundError(f"Expected downloaded GGUF file not found: {primary_path}")

    elapsed = max(0.01, time.monotonic() - start_ts)
    actual_bytes = sum((target_repo_dir / rel).stat().st_size for rel in variant.files if (target_repo_dir / rel).exists())
    mb_s = (actual_bytes / (1024**2)) / elapsed
    if status_callback:
        status_callback(f"Downloaded in {elapsed:.1f}s ({mb_s:.1f} MB/s): {primary_path}")

    if save_to_drive_cache and is_drive_cache_available(drive_cache_dir):
        assert drive_cache_dir is not None
        copy_variant_between_dirs(
            variant,
            src_base_dir=local_dir,
            dst_base_dir=drive_cache_dir,
            max_workers=4,
            label="Saving to Drive cache",
            status_callback=status_callback,
        )

    return primary_path


def clear_downloaded_models(local_dir: str | Path = "/content/models") -> float:
    """Remove downloaded GGUF files under `local_dir` and return freed GiB."""
    root = Path(local_dir)
    if not root.exists():
        return 0.0
    total_bytes = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    return round(total_bytes / (1024**3), 2)
