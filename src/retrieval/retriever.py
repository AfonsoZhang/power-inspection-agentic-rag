"""多路召回入口

- retrieve_regulations: 规程文本召回（向量 + 轻量 BM25 混合召回，RRF 融合）
- retrieve_cases: 历史案例召回（支持 asset_type / defect_type / asset_id 元数据过滤）
- retrieve_asset_history: 该资产的巡检历史（结构化检索，无需向量化）
- fuse_rrf: 多路结果 RRF 融合
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

from ..config import load_config
from ..generation.llm_client import embed_text
from ..ingestion.text_loader import get_asset_history, load_assets, load_regulation_chunks
from ..router.intent_router import ASSET_ID_RE, extract_asset_id
from .vector_store import get_or_create_collection, query

_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_CJK_RUN_RE = re.compile(r"[一-龥]+")


def tokenize_hybrid(text: str) -> list[str]:
    """轻量中英混合分词（零外部依赖）：英文/数字按词，中文按字 + bigram。"""
    lower = text.lower()
    tokens = _ASCII_TOKEN_RE.findall(lower)
    for run in _CJK_RUN_RE.findall(lower):
        tokens.extend(run)
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


def bm25_search(query_text: str, docs: list[dict], *, top_k: int = 6,
                k1: float = 1.5, b: float = 0.75) -> list[dict]:
    """纯 Python 轻量 BM25，用于和向量检索互补（编号、短表格、精确术语）。"""
    q_tokens = tokenize_hybrid(query_text)
    if not q_tokens or not docs or top_k <= 0:
        return []

    tokenized = [tokenize_hybrid(d.get("document", "")) for d in docs]
    n_docs = len(docs)
    avgdl = sum(len(t) for t in tokenized) / n_docs or 1.0

    df: Counter[str] = Counter()
    for toks in tokenized:
        df.update(set(toks))

    q_counts = Counter(q_tokens)
    scored: list[tuple[float, int]] = []
    for idx, toks in enumerate(tokenized):
        if not toks:
            continue
        tf = Counter(toks)
        dl = len(toks)
        score = 0.0
        for term, qf in q_counts.items():
            f = tf.get(term, 0)
            if f == 0:
                continue
            idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            denom = f + k1 * (1.0 - b + b * dl / avgdl)
            score += qf * idf * (f * (k1 + 1.0) / denom)
        if score > 0:
            scored.append((score, idx))

    scored.sort(key=lambda x: x[0], reverse=True)
    out: list[dict] = []
    for s, idx in scored[:top_k]:
        item = dict(docs[idx])
        item["bm25_score"] = round(s, 4)
        out.append(item)
    return out


def regulation_lexical_query(question: str) -> str:
    """Bridge field vocabulary to regulation terms on the BM25 branch only."""
    terms = []
    if re.search(r"盐雾|盐污|盐密|esdd", question, re.I):
        terms.append("等值附盐密度 ESDD 污秽等级")
    if (re.search(r"复查|复验|复检|复测|验收|消缺", question)
            and re.search(r"多久|多长|几[天日]|何时|时间|时限|期限|周期|频次|间隔", question)):
        terms.append("验收时效 处置时效 验证周期")
    return " ".join([question, *terms])


def retrieve_regulations(question: str, top_k: int | None = None) -> list[dict]:
    cfg = load_config()
    top_k = top_k or cfg["retrieval"]["text_top_k"]
    coll = get_or_create_collection(cfg["vector_store"]["regulations_collection"])
    emb = embed_text(question)
    vec_hits = query(coll, emb, top_k=top_k)

    # 词法 BM25 补位（对编号、短表格和精确术语更敏感），再经 RRF 融合
    reg_docs = [
        {
            "id": c.chunk_id,
            "document": c.text,
            "metadata": {"source": c.source, "section_path": c.section_path},
        }
        for c in load_regulation_chunks()
    ]
    lex_hits = bm25_search(regulation_lexical_query(question), reg_docs, top_k=top_k)
    if not lex_hits:
        return vec_hits
    return fuse_rrf([vec_hits, lex_hits], top_k=top_k)


def retrieve_cases(question: str, *, defect_type: str | None = None,
                   asset_type: str | None = None,
                   asset_id: str | None = None,
                   top_k: int | None = None) -> list[dict]:
    cfg = load_config()
    top_k = top_k or cfg["retrieval"]["case_top_k"]
    coll = get_or_create_collection(cfg["vector_store"]["cases_collection"])
    emb = embed_text(question)

    def _build_where(aid: str | None) -> dict[str, Any] | None:
        filters: list[dict] = []
        if defect_type:
            filters.append({"defect_type": {"$eq": defect_type}})
        if asset_type:
            filters.append({"asset_type": {"$eq": asset_type}})
        if aid:
            filters.append({"asset_id": {"$eq": aid}})
        if len(filters) == 1:
            return filters[0]
        if len(filters) > 1:
            return {"$and": filters}
        return None

    if asset_id:
        return query(coll, emb, top_k=top_k, where=_build_where(asset_id))

    vec_hits = query(coll, emb, top_k=top_k, where=_build_where(None))
    # 问题里直接带资产编号时，补一路精确 asset_id 过滤并融合，避免向量漏掉编号匹配
    inferred_aid = extract_asset_id(question)
    if inferred_aid:
        exact_hits = query(coll, emb, top_k=top_k, where=_build_where(inferred_aid))
        if exact_hits:
            # Preserve every exact match that fits the budget for a single named
            # asset. RRF alone can evict it in favor of an unrelated vector hit.
            if len({m.upper() for m in ASSET_ID_RE.findall(question)}) == 1:
                exact_ids = {hit["id"] for hit in exact_hits}
                ranked = fuse_rrf([exact_hits, vec_hits], top_k=len(exact_hits) + len(vec_hits))
                ranked.sort(key=lambda hit: hit["id"] not in exact_ids)
                return ranked[:top_k]
            return fuse_rrf([exact_hits, vec_hits], top_k=top_k)
    return vec_hits


def retrieve_asset_card(asset_id: str) -> dict | None:
    return load_assets().get(asset_id)


def retrieve_asset_history(asset_id: str, limit: int = 5) -> list[dict]:
    history = get_asset_history(asset_id)
    history.sort(key=lambda h: h["date"], reverse=True)
    return history[:limit]


def fuse_rrf(result_lists: list[list[dict]], k: int | None = None,
             top_k: int | None = None) -> list[dict]:
    """Reciprocal Rank Fusion: 不同路召回得分量纲不同，按排名融合更稳健。

    k / top_k 缺省时取 config.yaml 的 retrieval.rrf_k / retrieval.rerank_top_k。
    """
    cfg = load_config()["retrieval"]
    k = cfg["rrf_k"] if k is None else k
    top_k = cfg["rerank_top_k"] if top_k is None else top_k
    score: dict[str, float] = defaultdict(float)
    seen: dict[str, dict] = {}
    for results in result_lists:
        for rank, item in enumerate(results):
            cid = item["id"]
            score[cid] += 1.0 / (k + rank + 1)
            seen.setdefault(cid, item)
    ranked = sorted(score.items(), key=lambda x: x[1], reverse=True)
    out: list[dict] = []
    for cid, s in ranked[:top_k]:
        item = dict(seen[cid])
        item["fused_score"] = s
        out.append(item)
    return out
