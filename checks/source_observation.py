"""memory_governor/checks/source_observation.py — Filesystem/source observation checks.

Implements check class SOURCE_OBSERVATION: inspect files, JSON/YAML parse,
git state, package metadata.  Results are scoped to observed artifacts,
not natural-language truth.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FileObservationResult:
    """Result of observing a single filesystem artifact."""
    path: str
    exists: bool
    kind: str  # "file", "directory", "symlink", "missing"
    size: int = 0
    sha256: str | None = None
    content_preview: str | None = None
    parse_status: str = ""  # "ok", "json-parse-error", "yaml-parse-error", "binary"
    parse_result: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "path": self.path,
            "exists": self.exists,
            "kind": self.kind,
            "size": self.size,
            "parse_status": self.parse_status,
            "notes": self.notes,
        }
        if self.sha256 is not None:
            d["sha256"] = self.sha256
        if self.content_preview is not None:
            d["content_preview"] = self.content_preview
        if self.parse_result is not None:
            d["parse_result"] = self.parse_result
        return d


def _read_text_preview(path: Path, limit: int = 2048) -> tuple[str, str]:
    """Read a text preview and determine parse status.

    Returns (preview, parse_status) where parse_status may be ok / various errors.
    """
    try:
        with open(path, "rb") as f:
            raw = f.read(limit * 4)
    except OSError:
        return ("", "read-error")

    # Binary heuristics
    if b"\x00" in raw[:4096]:
        return ("", "binary")

    text = raw.decode("utf-8", errors="replace")[:limit]
    ext = path.suffix.lower()

    if ext == ".json":
        try:
            json.loads(text)
            return (text, "ok")
        except json.JSONDecodeError:
            return (text, "json-parse-error")

    if ext in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-untyped]
            yaml.safe_load(text)
            return (text, "ok")
        except Exception:
            return (text, "yaml-parse-error")

    return (text, "ok")


def observe_file(
    path: str | Path,
    *,
    include_content: bool = False,
    content_limit: int = 2048,
) -> FileObservationResult:
    """Observe a single filesystem path and return a scoped observation result.

    Does NOT claim natural-language truth; only records what is observable
    on the filesystem at the time of invocation.
    """
    p = Path(path)
    exists = p.exists()
    if not exists:
        return FileObservationResult(
            path=str(p),
            exists=False,
            kind="missing",
            notes=["File does not exist at observation time."],
        )

    stat = p.stat()
    size = stat.st_size
    kind = "file"
    if p.is_dir():
        kind = "directory"
    elif p.is_symlink():
        kind = "symlink"

    sha256: str | None = None
    if kind == "file":
        try:
            sha256 = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            pass

    content_preview: str | None = None
    parse_status = ""
    parse_result: dict[str, Any] | None = None
    if include_content and kind == "file":
        preview, parse_status = _read_text_preview(p, limit=content_limit)
        content_preview = preview
        if parse_status == "ok" and p.suffix.lower() == ".json":
            try:
                parse_result = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                parse_status = "json-parse-error"

    notes: list[str] = []
    if kind == "directory":
        try:
            entries = [e.name for e in p.iterdir()]
            notes.append(f"Directory contains {len(entries)} entries.")
        except OSError:
            notes.append("Directory listing failed.")
    if parse_status and parse_status != "ok":
        notes.append(f"Parse status: {parse_status}")

    return FileObservationResult(
        path=str(p),
        exists=exists,
        kind=kind,
        size=size,
        sha256=sha256,
        content_preview=content_preview,
        parse_status=parse_status or "ok",
        parse_result=parse_result,
        notes=notes,
    )


def observe_filesystem(
    base_dir: str | Path,
    patterns: list[str] | None = None,
) -> list[FileObservationResult]:
    """Observe multiple files under a directory matching glob patterns.

    Defaults to observing common config/metadata files if no patterns given.
    """

    base = Path(base_dir)
    if not base.exists():
        return []

    if patterns is None:
        # Sensible defaults for project-scoped observation
        patterns = [
            "package.json",
            "package-lock.json",
            "pnpm-lock.yaml",
            "yarn.lock",
            "pyproject.toml",
            "requirements.txt",
            "poetry.lock",
            ".git/config",
            "README*",
        ]

    results: list[FileObservationResult] = []
    for pat in patterns:
        for p in base.rglob(pat):
            results.append(observe_file(p))

    return results
