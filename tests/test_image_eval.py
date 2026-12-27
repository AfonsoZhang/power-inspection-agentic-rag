"""Real sample files and offline provider boundaries, without any API credentials."""
import base64
import json
import sys

import pytest

from eval import ragas_eval as judge
from eval.check_images import ROOT, inspect_inputs
from eval.retrieval_eval import load_samples
from src.agent import agent
from src.generation.llm_types import LLMResponse

IMAGES = [s for s in load_samples() if s.get("image_path")]


def test_five_real_images_and_both_provider_payloads():
    archived = json.loads((ROOT / "eval/results/image_inputs.json").read_text(encoding="utf-8"))
    result = inspect_inputs(IMAGES)
    assert result == archived
    assert [r["qid"] for r in result["images"]] == ["V01", "V02", "V03", "V04", "V05"]
    assert len({r["sha256"] for r in result["images"]}) == 5


def test_detect_broken_or_ambiguous_image_inputs(tmp_path):
    with pytest.raises(ValueError, match="unresolved"):
        inspect_inputs([{**IMAGES[0], "reference_chunks": ["incorrect::chapter"]}])
    with pytest.raises(ValueError, match="repeated"):
        inspect_inputs([IMAGES[0], IMAGES[0]])
    with pytest.raises(ValueError, match="outside"):
        inspect_inputs([{**IMAGES[0], "image_path": str(ROOT / IMAGES[0]["image_path"])}], tmp_path)
    with pytest.raises(FileNotFoundError):
        inspect_inputs([{**IMAGES[0], "image_path": "missing.jpg"}], tmp_path)


@pytest.mark.parametrize("sample", IMAGES, ids=[s["qid"] for s in IMAGES])
def test_image_reaches_real_agent_before_provider_boundary(sample, monkeypatch):
    calls = []

    def capture(messages, **options):
        image, text = messages[0]["content"]
        calls.append((options["multimodal"], text["text"], base64.b64decode(image["data"])))
        return LLMResponse(text="offline response")

    monkeypatch.setattr(agent, "complete", capture)
    answer = judge.run_agent_image(sample["question"], sample["image_path"])
    assert answer["answer"] == "offline response"
    assert calls == [(True, sample["question"], (ROOT / sample["image_path"]).read_bytes())]


def test_missing_vlm_surfaces_each_skip_and_fails_image_only_command(monkeypatch, tmp_path):
    monkeypatch.setattr(judge, "vlm_available", lambda: False)
    monkeypatch.setattr(judge, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(judge, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["ragas_eval.py", "--images-only"])
    monkeypatch.setattr(judge, "run_agent_image", lambda *a: pytest.fail("model call"))
    with pytest.raises(SystemExit) as exit_status:
        judge.main()
    assert exit_status.value.code == 1
    result = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert result["summaries"]["agent_image"] == {"total": 5, "n": 0, "skipped": 5, "failed": 0}
    assert [x["qid"] for x in result["details"]["agent_image"]] == [s["qid"] for s in IMAGES]
    assert result["summaries"]["agent_text"]["total"] == 0


def test_partial_or_invalid_judging_cannot_pollute_means():
    valid = {"faithfulness": 4, "answer_relevancy": 3, "context_precision": 2, "elapsed_s": .5}
    rows = [valid, {**valid, "context_precision": 0}, {**valid, "faithfulness": True},
            {**valid, "answer_relevancy": 6}, {"error": "unavailable"}, {"skipped": "no_vlm"}]
    result = judge.compute_summary(rows)
    assert (result["n"], result["total"], result["skipped"], result["failed"]) == (1, 6, 1, 4)
    assert result["context_precision"] == 2 and result["avg_latency_s"] == .5


def test_successful_image_run_and_partial_judge_have_distinct_exit_codes(monkeypatch, tmp_path):
    monkeypatch.setattr(judge, "ROOT", tmp_path)
    monkeypatch.setattr(judge, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(judge, "vlm_available", lambda: True)
    monkeypatch.setattr(sys, "argv", ["ragas_eval.py", "--images-only"])
    monkeypatch.setattr(judge, "run_agent_image", lambda *a: {
        "answer": "offline", "contexts": [], "turns": 1, "elapsed_s": .1})
    scores = {"faithfulness": 4, "answer_relevancy": 3, "context_precision": 2}
    monkeypatch.setattr(judge, "judge_one", lambda *a: scores)
    judge.main()
    first = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert first["summaries"]["agent_image"]["n"] == 5
    scores["context_precision"] = 0
    with pytest.raises(SystemExit) as result:
        judge.main()
    assert result.value.code == 1
    assert len(list(tmp_path.glob("*.json"))) == 2
