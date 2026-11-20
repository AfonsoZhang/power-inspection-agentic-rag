"""文本切片、混合检索（BM25 + RRF）与 VLM 检测解析单测（零外部模型依赖）"""
import pytest

from src.detection.yolo_stub import _parse_json, detect_to_query
from src.ingestion.text_loader import _parse_markdown_sections, _split_long, load_regulation_chunks
from src.retrieval.retriever import bm25_search, fuse_rrf, tokenize_hybrid


def test_split_long_rejects_invalid_overlap_and_chunk_size():
    with pytest.raises(ValueError):
        _split_long("abc", chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        _split_long("abcdef", chunk_size=4, overlap=4)
    with pytest.raises(ValueError):
        _split_long("abcdef", chunk_size=4, overlap=-1)


def test_parse_markdown_sections_ignores_hashes_inside_fenced_code():
    md = (
        "# 规程\n"
        "## 第一节\n"
        "正文内容\n"
        "```python\n"
        "# 这是代码注释，不是标题\n"
        "x = 1\n"
        "```\n"
        "## 第二节\n"
        "第二段\n"
    )
    sections = _parse_markdown_sections(md)
    paths = [p for p, _ in sections]
    assert paths == ["规程 > 第一节", "规程 > 第二节"]
    assert "# 这是代码注释，不是标题" in sections[0][1]


def test_load_regulation_chunks_returns_nonempty_chunks():
    chunks = load_regulation_chunks()
    assert len(chunks) > 0
    assert all("::" in c.chunk_id and c.text for c in chunks)


def test_bm25_and_fuse_rrf_rank_exact_terms_first():
    docs = [
        {"id": "d1", "document": "JN-110-052 复合绝缘子伞裙撕裂 4cm 处理记录"},
        {"id": "d2", "document": "导线断股截面积超过 17% 属于 I 级缺陷"},
        {"id": "d3", "document": "杆塔基础沉降例行巡视周期 90 天"},
    ]
    assert "jn-110-052" in tokenize_hybrid("查询 JN-110-052 历史")
    hits = bm25_search("JN-110-052 伞裙撕裂", docs, top_k=2)
    assert hits and hits[0]["id"] == "d1"

    fused = fuse_rrf([[docs[1], docs[0]], [docs[0], docs[2]]], k=60, top_k=2)
    assert fused[0]["id"] == "d1"
    assert fused[0]["fused_score"] > fused[1]["fused_score"]


def test_yolo_stub_parse_json_handles_string_keywords_null_and_multiple_braces():
    raw = '前文说明 {非JSON}\n```json\n{"device_type": "绝缘子", "candidate_defects": null, "keywords": "伞裙撕裂"}\n```\n附注 {另一个}'
    parsed = _parse_json(raw)
    assert parsed["device_type"] == "绝缘子"
    assert parsed["defects"] == []
    assert parsed["keywords"] == ["伞裙撕裂"]
    q = detect_to_query(parsed)
    assert "伞裙撕裂" in q
    assert "伞, 裙" not in q
