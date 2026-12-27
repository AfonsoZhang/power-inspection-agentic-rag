"""Check query behavior, source coverage, and the two retrieval suites offline."""

import json
import sys

from eval import retrieval_eval
from eval.check_images import ROOT
from eval.retrieval_eval import chunk_matches, load_samples
from src.ingestion.text_loader import load_assets, load_defect_cases, load_regulation_chunks
from src.retrieval import retriever


def test_verify_all_source_ids_offline():
    sources = [c.chunk_id for c in load_regulation_chunks()]
    cases = {c["case_id"] for c in load_defect_cases()}
    assets = load_assets()
    for item in load_samples():
        for ref in item["reference_chunks"]:
            kind, _, target = ref.partition("::")
            if kind == "case":
                assert target in cases
            elif kind == "asset":
                assert target in assets
            else:
                assert any(chunk_matches(chunk, ref) for chunk in sources), (item["qid"], ref)


def test_frozen_text_sample_membership_and_denominator():
    text = [s for s in load_samples() if not s.get("image_path")]
    for k in (6, 8):
        snapshot = json.loads((ROOT / f"eval/results/retrieval_k{k}.json").read_text(encoding="utf-8"))
        rows = snapshot["per_sample"]
        assert [s["qid"] for s in text] == [row["qid"] for row in rows]
        assert snapshot["summary"]["skipped_multimodal"] == [s["qid"] for s in load_samples() if s.get("image_path")]
        assert len(rows) == 15
        for s, row in zip(text, rows, strict=True):
            targets = [ref for ref in s["reference_chunks"] if not ref.startswith("asset::")]
            assert row["n_refs"] == len(targets)
            assert set(row["missed"]) <= set(targets)
            assert row["n_matched"] + len(row["missed"]) == len(targets)
        assert round(sum(row["recall"] for row in rows) / len(rows), 4) == 0.9111


def test_single_asset_exact_hits_are_kept_within_budget(monkeypatch):
    exact = [{"id": c["case_id"]} for c in load_defect_cases() if c["asset_id"] == "JN-110-052"]
    other = [{"id": f"other-{i}"} for i in range(3)]
    monkeypatch.setattr(retriever, "get_or_create_collection", lambda *_: object())
    monkeypatch.setattr(retriever, "embed_text", lambda *_: [])
    monkeypatch.setattr(retriever, "query",
                        lambda *a, where, top_k: (exact if where else other)[:top_k])
    question = next(s["question"] for s in load_samples() if s["qid"] == "Q11")
    result = retriever.retrieve_cases(question, top_k=3)
    assert [r["id"] for r in result] == ["C0002", "C0003", "C0012"]
    assert retriever.retrieve_cases("historical cases", top_k=3) == other
    multi = retriever.retrieve_cases(question + " QD-110-077", top_k=3)
    assert multi == retriever.fuse_rrf([exact, other], top_k=3)


def test_lexical_expansion_leaves_vectors_and_unrelated_questions_unchanged(monkeypatch):
    raw = "巡检照片选用多长焦距？"
    assert retriever.regulation_lexical_query(raw) == raw
    assert retriever.regulation_lexical_query("复测导线温升") == "复测导线温升"
    calls = []
    monkeypatch.setattr(retriever, "get_or_create_collection", lambda *_: object())
    monkeypatch.setattr(retriever, "embed_text", lambda q: calls.append(q) or [])
    monkeypatch.setattr(retriever, "query", lambda *a, **kw: [])
    questions = ["海边盐雾对清扫有影响吗？", "多久进行消缺验收？"]
    for question, heading in zip(questions, ["污秽闪络", "时效要求"], strict=True):
        hits = retriever.retrieve_regulations(question, top_k=3)
        assert any(heading in h["id"] for h in hits)
    assert calls == questions


def test_each_diagnostic_question_has_resolvable_sources():
    checks = load_samples(ROOT / "eval/retrieval_checks.jsonl")
    assert len(checks) == len({q["question"] for q in checks}) == 12
    assert not {q["question"] for q in checks} & {q["question"] for q in load_samples()}
    sources = [c.chunk_id for c in load_regulation_chunks()]
    cases = {c["case_id"] for c in load_defect_cases()}
    for q in checks:
        for ref in q["reference_chunks"]:
            if ref.startswith("case::"):
                assert ref[6:] in cases
            else:
                assert any(chunk_matches(chunk, ref) for chunk in sources)


def test_evidence_keeps_golden_and_diagnostic_scores_separate():
    paired = json.loads((ROOT / "eval/results/paired_retrieval.json").read_text(encoding="utf-8"))
    assert paired["k"] == [6, 8]
    for key, samples in [("golden", [s for s in load_samples() if not s.get("image_path")]),
                         ("checks", load_samples(ROOT / "eval/retrieval_checks.jsonl"))]:
        suite = paired["suites"][key]
        rows = suite["questions"]
        assert [q["qid"] for q in samples] == [row["qid"] for row in rows]
        for side in ("before", "after"):
            for row, sample in zip(rows, samples, strict=True):
                refs = {r for r in sample["reference_chunks"] if not r.startswith("asset::")}
                assert row["n_refs"] == len(refs)
                assert set(row[side]["missed"]) <= refs
                assert len(row[side]["missed"]) + row[side]["matched"] == len(refs)
                assert 1 <= row[side]["first_rank"] <= min(paired["k"])
            n = len(rows)
            avg = sum(row[side]["matched"] / row["n_refs"] for row in rows) / n
            mrr = sum(1 / row[side]["first_rank"] for row in rows) / n
            assert suite[side]["n_questions"] == n
            assert suite[side]["recall_at_k"] == round(avg, 4)
            assert suite[side]["mrr"] == round(mrr, 4)


def test_text_reruns_preserve_published_baselines(monkeypatch, tmp_path):
    baseline = tmp_path / "retrieval_k6.json"
    baseline.write_bytes(b"unchanged")
    monkeypatch.setattr(retrieval_eval, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(retrieval_eval, "ROOT", tmp_path)
    archived = json.loads((ROOT / "eval/results/retrieval_k6.json").read_text(encoding="utf-8"))
    for flag, name in [([], "current"), (["--checks"], "checks")]:
        def run(k, *, checks, expected=bool(flag)):
            assert k == 6 and checks == expected
            return archived
        monkeypatch.setattr(retrieval_eval, "evaluate", run)
        monkeypatch.setattr(sys, "argv", ["retrieval_eval.py", *flag])
        retrieval_eval.main()
        assert (tmp_path / f"retrieval_{name}_k6.json").exists()
        assert baseline.read_bytes() == b"unchanged"
