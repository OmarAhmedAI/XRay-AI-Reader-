"""Markdown frontmatter parser and section chunker for the Medical Knowledge Base."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class KBChunk:
    evidence_id: str
    source_title: str
    organization: str
    modality: str
    section: str
    content: str
    url: str
    tags: tuple[str, ...]
    searchable_text: str


_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)


def _parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        return {}, raw
    meta_block, body = match.group(1), match.group(2)
    meta: dict[str, str] = {}
    for line in meta_block.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip()
    return meta, body


def load_kb_chunks(kb_dir: str | Path) -> list[KBChunk]:
    """Load and section-chunk all .md documents in the medical knowledge base directory."""
    kb_path = Path(kb_dir)
    if not kb_path.exists():
        return []

    chunks: list[KBChunk] = []
    for md_file in sorted(kb_path.glob("*.md")):
        raw = md_file.read_text(encoding="utf-8")
        meta, body = _parse_frontmatter(raw)
        title = meta.get("title", md_file.stem.replace("_", " ").title())
        org = meta.get("organization", "Clinical Reference")
        modality = meta.get("modality", "general").lower()
        url = meta.get("url", "")
        tags = tuple(t.strip().lower() for t in meta.get("tags", "").split(",") if t.strip())

        sections = re.split(r"(?m)^##\s+", body.strip())
        for sec in sections:
            sec = sec.strip()
            if not sec:
                continue
            lines = sec.splitlines()
            section_name = lines[0].strip()
            content = "\n".join(lines[1:]).strip()
            if not content:
                continue
            digest = hashlib.sha1(f"{md_file.stem}:{section_name}".encode("utf-8")).hexdigest()[:8]
            evidence_id = f"kb_{md_file.stem[:12]}_{digest}"
            searchable = f"{title} {section_name} {' '.join(tags)} {content}"
            chunks.append(
                KBChunk(
                    evidence_id=evidence_id,
                    source_title=title,
                    organization=org,
                    modality=modality,
                    section=section_name,
                    content=content,
                    url=url,
                    tags=tags,
                    searchable_text=searchable,
                )
            )
    return chunks
