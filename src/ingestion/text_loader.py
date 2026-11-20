"""规程 Markdown 加载与切片

切片策略：
- 优先按 Markdown 二级 / 三级标题切分（语义完整性优先）
- 单段超过 chunk_size 时再做滑窗式二次切分
- 每个 chunk 携带 (source, section_path) 元数据，用于引用溯源
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from ..config import load_config

HEADING_RE = re.compile(r"^(#{1,4})\s+(.*)$")


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    section_path: str
    char_count: int

    def to_dict(self) -> dict:
        return asdict(self)


def _split_long(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size 必须为正整数，当前为 {chunk_size}")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(f"chunk_overlap 必须满足 0 <= overlap < chunk_size（当前 {overlap} vs {chunk_size}）")
    if len(text) <= chunk_size:
        return [text]
    out: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        out.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return out


def load_regulation_chunks() -> list[Chunk]:
    cfg = load_config()
    reg_dir: Path = cfg["_paths"]["regulations_dir"]
    chunk_size = cfg["ingestion"]["chunk_size"]
    overlap = cfg["ingestion"]["chunk_overlap"]

    chunks: list[Chunk] = []
    for md_path in sorted(reg_dir.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        sections = _parse_markdown_sections(text)
        local_idx = 0
        for sec_path, sec_body in sections:
            for piece in _split_long(sec_body, chunk_size, overlap):
                cid = f"{md_path.stem}::{sec_path}::{local_idx}"
                local_idx += 1
                chunks.append(
                    Chunk(
                        chunk_id=cid,
                        text=f"# {sec_path}\n{piece}".strip(),
                        source=md_path.name,
                        section_path=sec_path,
                        char_count=len(piece),
                    )
                )
    return chunks


def _parse_markdown_sections(text: str) -> list[tuple[str, str]]:
    """按标题层级把 Markdown 拆成 (section_path, body) 列表（忽略代码块内的 #）。"""
    lines = text.splitlines()
    stack: list[tuple[int, str]] = []
    sections: list[tuple[str, list[str]]] = []
    current_path: str | None = None
    current_body: list[str] = []
    in_fence = False

    def flush():
        if current_path is not None:
            sections.append((current_path, current_body[:]))

    for line in lines:
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            current_body.append(line)
            continue
        m = None if in_fence else HEADING_RE.match(line)
        if m:
            flush()
            level = len(m.group(1))
            title = m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current_path = " > ".join(t for _, t in stack)
            current_body = []
        else:
            current_body.append(line)
    flush()

    return [(p, "\n".join(b).strip()) for p, b in sections if "".join(b).strip()]


@lru_cache(maxsize=8)
def _load_jsonl_cached(path_str: str, mtime_ns: int) -> tuple[dict, ...]:
    out: list[dict] = []
    with Path(path_str).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return tuple(out)


@lru_cache(maxsize=8)
def _load_assets_cached(path_str: str, mtime_ns: int) -> dict[str, dict]:
    items = json.loads(Path(path_str).read_text(encoding="utf-8"))
    return {a["asset_id"]: a for a in items}


def load_defect_cases() -> list[dict]:
    path: Path = load_config()["_paths"]["defect_cases"]
    return list(_load_jsonl_cached(str(path), path.stat().st_mtime_ns))


def case_to_text(case: dict) -> str:
    """把案例 JSON 拼接成可向量化的描述文本"""
    return (
        f"[案例 {case['case_id']}] "
        f"资产: {case.get('asset_id', '')} ({case.get('asset_type', '')}); "
        f"缺陷: {case.get('defect_type', '')}; "
        f"等级: {case.get('severity', '')}; "
        f"描述: {case.get('description', '')}; "
        f"处置: {case.get('treatment', '')}; "
        f"结果: {case.get('result', '')}; "
        f"参考规程: {case.get('regulation_ref', '')}; "
        f"标签: {', '.join(case.get('image_tags', []))}"
    )


def load_assets() -> dict[str, dict]:
    path: Path = load_config()["_paths"]["asset_registry"]
    return dict(_load_assets_cached(str(path), path.stat().st_mtime_ns))


def load_inspection_history() -> list[dict]:
    path: Path = load_config()["_paths"]["inspection_history"]
    return list(_load_jsonl_cached(str(path), path.stat().st_mtime_ns))


def get_asset_history(asset_id: str) -> list[dict]:
    return [h for h in load_inspection_history() if h["asset_id"] == asset_id]
