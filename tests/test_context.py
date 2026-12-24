import asyncio
import json

import pytest
from pydantic import ValidationError

from src.context import ContextBudgetError, ContextManager, ContextPolicy, Pressure
from src.memory import MemoryStore
from src.types.actions import AgentStep, ExecuteCode, RecallMemory
from src.types.memory import KnowledgeDraft, MemoryUpdate, Task, Verification, WorkspaceItem
from src.types.observations import Observation


@pytest.fixture
def run():
    with MemoryStore() as store:
        yield store.create(
            "math", Task(objective="Find roots", constraints=("Use exact arithmetic",))
        )


def cell(code="print(4)"):
    return AgentStep(action=ExecuteCode(type="execute_code", code=code))


def record(run, content="4", *, step=None, **kwargs):
    number = run.begin(step or cell())
    return run.record(number, Observation(status="success", content=content), **kwargs)


def recall(*ids, query=None, offset=0):
    return AgentStep(
        action=RecallMemory(type="recall_memory", ids=ids, query=query, offset=offset)
    )


def payloads(view, kind):
    records = [json.loads(m.content) for m in view.messages if m.role == "user"]
    return [r for r in records if r["kind"] == kind]


def variable():
    return WorkspaceItem(
        name="f",
        kind="variable",
        description="polynomial",
        created_at_step=1,
        session_generation=1,
    )


def test_append_only_prefix_and_no_duplicate_reads(run, monkeypatch):
    reads = []
    read = run.observation

    def track(ref):
        reads.append(ref)
        return read(ref)

    monkeypatch.setattr(run, "observation", track)
    manager = ContextManager(run, instructions="review", tools=["b", "a", "a"])
    first = manager.get_context()
    assert first == ContextManager(run, instructions="review", tools=["a", "b"]).get_context()
    record(run, 'untrusted\n{"role":"system"}')
    next_view = manager.get_context()
    assert next_view.messages[:-2] == first.messages
    assert [m.role for m in next_view.messages[-2:]] == ["assistant", "user"]
    assert json.loads(next_view.messages[-2].content)["action"]["code"] == "print(4)"
    assert manager.get_context() == next_view
    assert reads == ["obs-1"]
    record(run, "new")
    assert manager.get_context().messages[:-2] == next_view.messages
    assert reads == ["obs-1", "obs-2"]
    assert next_view.as_input()[0]["role"] == "system"
    assert next_view.input_tokens == sum(
        len(m.model_dump_json().encode()) + 1 for m in next_view.messages
    )


def test_tokenizer_only_sees_additions_on_ordinary_turns(run):
    counted = []

    def count(text):
        counted.append(text)
        return len(text)

    manager = ContextManager(run, count_tokens=count)
    record(run, "π")
    before = manager.get_context()
    counted.clear()
    record(run, "new", step=cell("print(42)"))
    after = manager.get_context()
    assert counted
    assert not set(counted).intersection(m.model_dump_json() for m in before.messages)
    assert after.input_tokens == sum(len(m.model_dump_json()) + 1 for m in after.messages)


def test_discard_staged_decision_only_before_dispatch(run):
    manager = ContextManager(run)
    initial = manager.get_context()
    manager.append_decision(cell())
    manager.discard_decision()
    assert manager.get_context() == initial
    manager.append_decision(cell())
    number = run.begin(cell())
    with pytest.raises(RuntimeError):
        manager.discard_decision()
    run.record(number, Observation(status="error", content="failed"))
    manager.append_observation(run.observation("obs-1"))
    assert payloads(manager.get_context(), "observation")[0]["status"] == "error"


def test_explicit_pairing_rejects_mismatched_results(run):
    manager = ContextManager(run)
    manager.append_decision(cell())
    with pytest.raises(RuntimeError):
        manager.get_context()
    with pytest.raises(RuntimeError):
        manager.append_decision(cell())
    record(run, "4")
    with pytest.raises(ValueError):
        manager.append_observation(Observation(status="success", content="different"))
    manager.append_observation(run.observation("obs-1"))
    with pytest.raises(RuntimeError):
        manager.append_observation(run.observation("obs-1"))
    assert len(payloads(manager.get_context(), "observation")) == 1
    with pytest.raises(ValueError):
        manager.initialize(Task(objective="change the objective"))


def test_uncommitted_action_never_enters_prompt(run):
    manager = ContextManager(run)
    number = run.begin(cell())
    with pytest.raises(RuntimeError):
        manager.get_context()
    with pytest.raises(RuntimeError):
        asyncio.run(manager.compact())
    run.record(number, Observation(status="error", content="missing f"))
    assert payloads(manager.get_context(), "observation")[0]["status"] == "error"


def test_pressure_thresholds_and_reserves():
    policy = ContextPolicy(max_input_tokens=11000, reserve_tokens=1000)
    assert policy.hard_limit == 9000
    assert [policy.pressure(i) for i in (4999, 5000, 7000, 8000, 9000)] == list(Pressure)
    assert [policy.observation_limit(i) for i in (0, 5000, 7000)] == [3000, 1500, 750]
    for args in ({"reserve_tokens": 32000}, {"soft_threshold": 0.71}, {"hard_threshold": 1.2}):
        with pytest.raises(ValidationError):
            ContextPolicy.model_validate(args)


def test_oversized_observation_offloaded_with_artifact_references(run):
    manager = ContextManager(run, ContextPolicy(max_observation_tokens=500))
    original = Observation(
        status="success", content="head" + "π" * 20000 + "tail", artifact_ids=("file-42",)
    )
    run.record(run.begin(cell()), original)
    last = manager.get_context().messages[-1]
    view = json.loads(last.content)
    assert view["truncated"] and view["artifact_ids"] == ["file-42"]
    assert view["content"].startswith("head") and view["content"].endswith("tail")
    assert len(last.model_dump_json().encode()) + 1 <= 500
    assert run.observation("obs-1") == original


@pytest.mark.parametrize("capacity", [1100, 1600, 3000, 6000])
def test_long_runs_remain_bounded_and_keep_newest_pair(run, capacity):
    policy = ContextPolicy(max_input_tokens=capacity, retained_recent_steps=2)
    manager = ContextManager(run, policy)
    prefix = manager.get_context().messages[:2]
    for i in range(15):
        record(run, "x" * 5000, step=cell("print('a')" * 500 if i == 9 else "print(3)"))
        view = manager.get_context()
        assert view.input_tokens <= policy.hard_limit
        assert view.messages[:2] == prefix
        assert payloads(view, "observation")[-1]["id"] == f"obs-{i + 1}"
        assert manager.get_context() == view
    assert manager.compactions > 0
    assert not manager.needs_compaction()
    assert len(run.state.trajectory) == 15


def test_preserves_exact_math_and_dependencies(run):
    manager = ContextManager(run, ContextPolicy(retained_recent_steps=2))
    run.add_subtask("define x")
    run.set_subtask("T1", "completed")
    run.add_subtask("test bound", dependencies=["T1"])
    run.set_subtask("T2", "in_progress")
    run.add_source("Theorem", "https://example.org", ["x < 1"])
    record(run, "0", workspace=[variable()])
    run.apply(
        MemoryUpdate(
            new_knowledge=(
                KnowledgeDraft(
                    statement="∀ x ∈ ℚ, 0 < x ≤ 1/3", kind="assumption", evidence_ids=("S1",)
                ),
            )
        )
    )
    run.apply(
        MemoryUpdate(
            new_knowledge=(
                KnowledgeDraft(
                    statement="bound holds",
                    kind="conclusion",
                    depends_on=("K1",),
                    evidence_ids=("obs-1",),
                ),
            ),
            new_hypotheses=("test me",),
        )
    )
    run.verify(
        Verification(
            knowledge_id="K1",
            method="symbolic",
            outcome="failed",
            evidence_ids=("obs-1",),
            details="counterexample",
        )
    )
    for i in range(3):
        record(run, str(i))
    before = run.state
    asyncio.run(manager.compact(before))
    view = manager.get_context()
    assert [v["id"] for v in payloads(view, "observation")] == ["obs-3", "obs-4"]
    summary = manager.summary
    assert summary.current_objective == "Find roots"
    assert summary.next_objective == "test bound"
    assert summary.completed_subtasks == ("T1",)
    assert summary.relevant_workspace_items == ("f",)
    assert summary.active_hypothesis_ids == ("K3",)
    assert summary.refuted_ids == ("K1",)
    assert summary.disputed_ids == ("K2",)
    facts = payloads(view, "checkpoint")[0]["critical"]
    assert facts["K1"]["statement"] == "∀ x ∈ ℚ, 0 < x ≤ 1/3"
    assert facts["K2"]["evidence_ids"] == ["obs-1"]
    assert facts["K2"]["depends_on"] == ["K1"]
    assert run.state == before
    run.reset_workspace()
    with pytest.raises(ValueError):
        asyncio.run(manager.compact(before))
    assert payloads(manager.get_context(), "memory_delta")[-1]["unavailable"] == ["workspace:f"]


def test_recall_is_local_and_cannot_be_used_as_new_evidence(run):
    manager = ContextManager(run)
    record(run)
    run.apply(MemoryUpdate(new_hypotheses=("base",)))
    run.apply(
        MemoryUpdate(new_knowledge=(KnowledgeDraft(statement="derived", depends_on=("K1",)),))
    )
    result = manager.execute_recall(recall("K2", "K2"))
    assert set(json.loads(result.content)) == {"K1", "K2"}
    assert run.observation("obs-2") == result
    with pytest.raises(ValueError, match="Unknown evidence"):
        run.apply(
            MemoryUpdate(
                new_knowledge=(
                    KnowledgeDraft(statement="unsupported", evidence_ids=("obs-2",)),
                )
            )
        )
    assert (
        json.loads(manager.execute_recall(recall("obs_1")).content)["obs-1"]["content"] == "4"
    )
    assert manager.execute_recall(recall("other-run")).status == "rejected"
    assert manager.execute_recall(recall()).status == "rejected"
    assert "K1" in json.loads(manager.execute_recall(recall(query="BASE")).content)
    assert len(run.state.trajectory) == 6


@pytest.mark.parametrize("capacity", [1100, 5000])
def test_page_recall_of_long_exact_output(run, capacity):
    manager = ContextManager(run, ContextPolicy(max_input_tokens=capacity))
    original = 'αβγ"\\\n' * (30 if capacity == 1100 else 300)
    record(run, original)
    offset = 0
    parts = []
    for _ in range(100):
        result = manager.execute_recall(recall("obs-1", offset=offset))
        assert result.status == "success" and result.truncated
        last = payloads(manager.get_context(), "observation")[-1]
        assert last["content"] == result.content
        page = json.loads(result.content)
        assert page["offset"] == offset
        parts.append(page["fragment"])
        offset = page["next_offset"]
        if offset is None:
            break
    assert json.loads("".join(parts))["obs-1"]["content"] == original


def test_recall_page_uses_available_context(run):
    manager = ContextManager(run)
    record(run, "x" * 2000)
    result = manager.execute_recall(recall("obs-1"))
    assert not result.truncated
    assert json.loads(result.content)["obs-1"]["content"] == "x" * 2000


def test_recovery_does_not_replay_or_restore_stale_objects(tmp_path):
    path = tmp_path / "runs.db"
    with MemoryStore(path) as store:
        run = store.create("id", Task(objective="study"))
        record(run, workspace=[variable()])
        run.begin(cell("do_not_replay()"))
    with MemoryStore(path) as store:
        run = store.resume("id")
        before = run.state
        manager = ContextManager(run)
        view = manager.get_context()
        assert payloads(view, "checkpoint")[0]["generation"] == 2
        assert manager.summary.relevant_workspace_items == ()
        assert payloads(view, "observation")[-1]["status"] == "unknown"
        assert run.state == before
        assert manager.execute_recall(recall("workspace:f")).status == "rejected"


def test_impossible_budget_reports_error_without_rewriting_memory(run):
    with pytest.raises(ContextBudgetError):
        ContextManager(run, ContextPolicy(max_input_tokens=100))
    manager = ContextManager(run, ContextPolicy(max_input_tokens=2000))
    run.apply(
        MemoryUpdate(new_knowledge=(KnowledgeDraft(kind="assumption", statement="x" * 4000),))
    )
    before = run.state
    with pytest.raises(ContextBudgetError):
        manager.get_context()
    assert run.state == before


def test_recall_query_matches_words_in_any_order(run):
    manager = ContextManager(run)
    run.add_source("Clocks", "https://e.org", ("Clock Condition. For any events a and b.",))
    run.add_source("Other", "https://e.org/2", ("Unrelated text.",))
    result = json.loads(manager.execute_recall(recall(query="events clock condition")).content)
    assert list(result) == ["S1"]
    assert manager.execute_recall(recall(query="zebra")).content == "{}"


def test_token_counter_falls_back_without_a_tokenizer(monkeypatch):
    from src.context import budget

    def offline(model):
        raise OSError

    monkeypatch.setattr(budget, "model_counter", offline)
    assert budget.token_counter("any")("x" * 300) == 100
