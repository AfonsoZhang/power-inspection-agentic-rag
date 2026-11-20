"""Agent / LangGraph / Crew 编排单测（通过 monkeypatch 隔离模型调用，免 API Key）"""
from src.agent import agent as agent_mod
from src.agent import crew as crew_mod
from src.agent import graph as graph_mod
from src.generation.llm_types import LLMResponse, ToolCall


def test_run_agent_preserves_raw_tool_output_and_stops_at_max_turns(monkeypatch):
    long_text = "规程条款" * 200  # > 300 字符
    calls = {"n": 0}

    def fake_complete(messages, *, system=None, tools=None, **kwargs):
        calls["n"] += 1
        if tools is not None:
            return LLMResponse(
                text="",
                tool_calls=[ToolCall(id=f"c{calls['n']}", name="lookup_asset", arguments={"asset_id": "JN-110-052"})],
            )
        return LLMResponse(text="收口回答")

    monkeypatch.setattr(agent_mod, "max_turns", lambda: 1)
    monkeypatch.setattr(agent_mod, "complete", fake_complete)
    monkeypatch.setattr(agent_mod, "execute_tool", lambda name, args: long_text)

    res = agent_mod.run_agent("测试问题")
    assert res.answer == "收口回答"
    tool_steps = [s for s in res.steps if s.step_type == "tool_result"]
    assert len(tool_steps) == 1
    assert len(tool_steps[0].content) < len(long_text)
    assert tool_steps[0].raw_content == long_text


def test_graph_plan_prefetch_respects_explicit_date():
    res = graph_mod._plan_prefetch("济南西郊 110kV 输电线路 2025-10-01 复飞怎么排？", "plan_mission")
    assert res is not None
    _, _, calls = res
    assert calls[0][0] == "plan_inspection_mission"
    assert calls[0][1]["reference_date"] == "2025-10-01"


def test_graph_collect_contexts_merges_prefetch_and_keeps_latest_tail():
    msgs = [
        {"role": "tool", "content": "旧资料" * 1000},
        {"role": "tool", "content": "最新反思证据_XYZ"},
    ]
    ctx = graph_mod._collect_contexts(msgs, prefetched="预取档案_ABC", max_chars=200)
    assert "最新反思证据_XYZ" in ctx

    short_ctx = graph_mod._collect_contexts(
        [{"role": "tool", "content": "补调工具结果"}],
        prefetched="预取档案_ABC",
        max_chars=2000,
    )
    assert "预取档案_ABC" in short_ctx and "补调工具结果" in short_ctx


def test_graph_reflect_resets_attempt_turn_so_tools_are_re_enabled(monkeypatch):
    seen_tools_flag: list[bool] = []
    grade_calls = {"n": 0}

    def fake_complete(messages, *, system=None, tools=None, **kwargs):
        seen_tools_flag.append(tools is not None)
        # 第 1 轮（首轮尝试，attempt_turn=0 < 1）：调工具
        if len(seen_tools_flag) == 1:
            return LLMResponse(tool_calls=[ToolCall(id="t1", name="lookup_asset", arguments={"asset_id": "JN-110-052"})])
        # 第 2 轮（首轮收口，attempt_turn=1 == limit，tools=None）：出初稿
        if len(seen_tools_flag) == 2:
            return LLMResponse(text="初稿回答")
        # 第 3 轮（反思后重置 attempt_turn=0，tools 必须重新开放！）：直接给修正稿
        return LLMResponse(text="反思后的完整回答")

    def fake_chat(messages, **kwargs):
        grade_calls["n"] += 1
        if grade_calls["n"] == 1:
            return '{"score": 2, "reason": "缺少关键规程依据"}'
        return '{"score": 5, "reason": "忠实完整"}'

    monkeypatch.setattr(graph_mod, "max_turns", lambda: 1)
    monkeypatch.setattr(graph_mod, "complete", fake_complete)
    monkeypatch.setattr(graph_mod, "chat", fake_chat)
    monkeypatch.setattr(agent_mod, "execute_tool", lambda name, args: "模拟工具输出")

    res = graph_mod.run_graph_agent("一般规程问题")
    assert res.answer == "反思后的完整回答"
    assert seen_tools_flag == [True, False, True]


def test_crew_skips_diagnostician_when_forbidden_or_empty(monkeypatch):
    visited: list[str] = []

    def fake_run_role(role, system, task, *, max_turns=4):
        visited.append(role)
        return f"{role} 输出", []

    monkeypatch.setattr(crew_mod, "_run_role", fake_run_role)

    # 1) 雷暴禁飞 → 跳过 diagnostician
    res_storm = crew_mod.run_crew(
        line_name="济南西郊 110kV 输电线路",
        reference_date="2025-10-01",
        weather={"condition": "雷暴", "wind_mps": 15.0, "gust_mps": 18.0,
                 "visibility_km": 2.0, "temperature_c": 15.0},
    )
    assert res_storm.clearance_verdict == "forbidden"
    assert "diagnostician" not in visited
    assert visited == ["planner", "dispatcher"]

    # 2) 不存在的线路（空塔位）→ 同样跳过 diagnostician
    visited.clear()
    res_empty = crew_mod.run_crew(line_name="不存在的 110kV 线路", reference_date="2025-10-01")
    assert res_empty.asset_ids == []
    assert res_empty.clearance_verdict == "empty"
    assert "diagnostician" not in visited
    assert visited == ["planner", "dispatcher"]
