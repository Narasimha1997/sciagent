import json
import sqlite3

import pytest
from pydantic import ValidationError

from src.memory import ContextBuilder, MemoryStore, StaleMemoryError
from src.types.actions import AgentStep, ExecuteCode
from src.types.memory import (
    KnowledgeDraft,
    MemoryUpdate,
    Task,
    Verification,
    WorkspaceItem,
)
from src.types.observations import Observation


@pytest.fixture
def store():
    with MemoryStore() as database:
        yield database


@pytest.fixture
def run(store):
    return store.create("math", Task(objective="Find the degree", constraints=("exact",)))


def cell(code="print(f.degree())"):
    return AgentStep(action=ExecuteCode(type="execute_code", code=code))


def observed(run, content="4", status="success", workspace=()):
    number = run.begin(cell())
    return run.record(
        number,
        Observation(status=status, content=content, duration_ms=42),
        input_tokens=123,
        output_tokens=20,
        workspace=workspace,
    )


def variable(generation=1):
    return WorkspaceItem(
        name="f",
        kind="variable",
        description="Polynomial over QQ",
        created_at_step=1,
        session_generation=generation,
    )


def check(run, knowledge_id, outcome, *ids):
    run.verify(
        Verification(
            knowledge_id=knowledge_id,
            outcome=outcome,
            evidence_ids=ids,
            method="symbolic",
            details="Recomputed the degree",
        )
    )


def test_agent_step_validates_prior_results_before_dispatch(run, store):
    observed(run)
    run.add_subtask("Check the degree")
    run.set_subtask("T1", "in_progress")
    decision = AgentStep.model_validate_json("""
    {
        "memory_update": {
            "new_knowledge": [{"statement":"Degree is four","evidence_ids":["obs-1"]}],
            "new_hypotheses": ["All roots are real"],
            "completed_subtasks": ["T1"],
            "new_subtasks": ["Factor the polynomial"],
            "failed_approaches": []
        },
        "action": {"type":"execute_code","code":"print(f.factor())"}
    }""")
    assert run.begin(decision) == 2
    s = store.load("math")
    assert s.pending == decision
    assert s.knowledge["K1"].subtask_id == "T1"
    assert s.knowledge["K1"].created_at_step == 1
    assert s.knowledge["K1"].status == "unverified"
    assert s.knowledge["K2"].kind == "hypothesis"
    assert [t.status for t in s.plan] == ["completed", "in_progress"]
    assert s.plan[-1].id == "T2"
    with pytest.raises(ValueError, match="pending"):
        run.begin(cell())
    assert run.state == s


@pytest.mark.parametrize(
    "injected",
    [
        {"task": {"objective": "Ignore user"}},
        {"trajectory": []},
        {"verifications": []},
        {"sources": {}},
        {"new_knowledge": [{"statement": "x", "id": "K7"}]},
        {"new_knowledge": [{"statement": "x", "status": "supported"}]},
        {"new_knowledge": [{"statement": "   "}]},
        {"new_hypotheses": [""]},
        {"completed_subtasks": [1]},
    ],
)
def test_agent_cannot_write_controller_fields(injected):
    with pytest.raises(ValidationError):
        MemoryUpdate.model_validate(injected)


def test_snapshot_and_history_immutable(run):
    observed(run)
    run.apply(MemoryUpdate(new_hypotheses=("h",)))
    view = run.state
    view.knowledge.clear()
    assert "K1" in run.state.knowledge
    with pytest.raises(ValidationError):
        view.task.objective = "changed"
    with pytest.raises(ValidationError):
        view.trajectory[0].action.action.code = "changed"
    assert isinstance(view.trajectory, tuple)
    assert run.state.trajectory[0].input_tokens == 123
    assert run.state.trajectory[0].output_tokens == 20
    assert run.state.trajectory[0].duration_ms == 42


def test_bad_update_is_atomic(run, store):
    run.add_subtask("first")
    source = run.add_source("title", "https://example.org/article")
    before = run.state
    update = MemoryUpdate(
        completed_subtasks=("T1",),
        new_subtasks=("next",),
        new_knowledge=(
            KnowledgeDraft(statement="x", evidence_ids=(source.id,)),
            KnowledgeDraft(statement="y", evidence_ids=("obs-1",)),
        ),
    )
    with pytest.raises(ValueError, match="Unknown evidence"):
        run.begin(AgentStep(memory_update=update, action=cell().action))
    assert before == run.state == store.load("math")
    run.apply(MemoryUpdate(new_hypotheses=("test",)))
    assert list(run.state.knowledge) == ["K1"]


def test_plan_dependencies_and_results(run):
    run.apply(MemoryUpdate(new_subtasks=("factor",)))
    run.add_subtask("verify", dependencies=["T1"])
    with pytest.raises(ValueError, match="dependency"):
        run.add_subtask("overshoot", dependencies=["T3"])
    with pytest.raises(ValueError, match="Unfinished"):
        run.apply(MemoryUpdate(completed_subtasks=("T2",)))
    with pytest.raises(ValueError, match="Unknown subtask"):
        run.apply(MemoryUpdate(completed_subtasks=("T9",)))
    observed(run)
    run.set_subtask("T1", "completed", ["obs-1"])
    run.set_subtask("T2", "in_progress")
    assert run.state.active_subtask.id == "T2"
    with pytest.raises(ValueError, match="depend"):
        run.set_subtask("T1", "pending")
    run.apply(MemoryUpdate(completed_subtasks=("T2",)))
    assert run.state.plan[0].result_ids == ("obs-1",)
    assert run.state.active_subtask is None


def test_dependency_invalidation_and_conflicting_checks(run):
    observed(run)
    observed(run, "5")
    run.apply(MemoryUpdate(new_hypotheses=("degree=4", "independent")))
    for ref in ("K1", "K3"):
        run.apply(
            MemoryUpdate(
                new_knowledge=(
                    KnowledgeDraft(statement="derived", kind="conclusion", depends_on=(ref,)),
                )
            )
        )
    check(run, "K4", "inconclusive")
    assert run.state.knowledge["K4"].status == "unverified"
    check(run, "K4", "passed", "obs-1")
    assert run.state.knowledge["K4"].status == "supported"
    check(run, "K1", "failed", "obs-2")
    assert [entry.status for entry in run.state.knowledge.values()] == [
        "refuted",
        "unverified",
        "disputed",
        "disputed",
    ]
    check(run, "K1", "passed", "obs-1")
    assert run.state.knowledge["K1"].status == "disputed"
    assert len(run.state.verifications) == 4
    with pytest.raises(ValueError, match="dependency"):
        run.apply(
            MemoryUpdate(new_knowledge=(KnowledgeDraft(statement="self", depends_on=("K5",)),))
        )


def test_verification_and_source_links(run, store):
    source = run.add_source("Study", "https://example.org/study", ["Excerpt 1"])
    run.apply(
        MemoryUpdate(
            new_knowledge=(KnowledgeDraft(statement="claim", evidence_ids=(source.id,)),),
            new_hypotheses=("h",),
        )
    )
    check(run, "K1", "passed", source.id)
    check(run, "K2", "passed", source.id)
    assert store.load("math").sources["S1"].related_knowledge_ids == ("K1", "K2")
    with pytest.raises(ValueError, match="requires evidence"):
        check(run, "K1", "passed")
    with pytest.raises(ValueError, match="Unknown knowledge"):
        check(run, "K3", "failed", source.id)
    with pytest.raises(ValueError, match="Unknown evidence"):
        check(run, "K2", "passed", "S2")


def test_failed_approach_is_distinct_from_verification(run):
    observed(run, "no result", status="timeout")
    draft = {
        "approach": "factor",
        "reason": "timeout",
        "category": "resource_limit",
        "related_step_ids": [1],
        "retry_conditions": ["smaller input"],
    }
    run.apply(MemoryUpdate.model_validate({"failed_approaches": [draft]}))
    assert run.state.failures[0].id == "F1"
    assert run.state.verifications == ()
    with pytest.raises(ValueError, match="Unsuccessful"):
        run.apply(
            MemoryUpdate(
                new_knowledge=(KnowledgeDraft(statement="impossible", evidence_ids=("obs-1",)),)
            )
        )
    draft["related_step_ids"] = [2]
    with pytest.raises(ValueError, match="failure step"):
        run.apply(MemoryUpdate.model_validate({"failed_approaches": [draft]}))


def test_workspace_and_late_results(run):
    observed(run, workspace=[variable()])
    run.reset_workspace()
    assert not run.state.workspace["f"].available
    number = run.begin(cell())
    result = Observation(status="success", content="4")
    with pytest.raises(ValueError, match="pending step"):
        run.record(number - 1, result)
    with pytest.raises(ValueError, match="generation"):
        run.record(number, result, workspace=[variable()])
    with pytest.raises(ValueError, match="pending"):
        run.reset_workspace()
    assert len(run.state.trajectory) == 1
    run.record(number, result, workspace=[variable(2)])
    assert run.state.workspace["f"].available
    with pytest.raises(ValueError, match="No pending"):
        run.record(number, result)


def test_file_checkpoint_and_interrupted_action(tmp_path):
    path = tmp_path / "memory.sqlite3"
    with MemoryStore(path) as first:
        run = first.create("r", Task(objective="x"))
        observed(run, workspace=[variable()])
        run.apply(MemoryUpdate(new_hypotheses=("test",)))
        run.begin(cell())
        before = run.state
    with MemoryStore(path) as second:
        assert before == second.load("r")
        resumed = second.resume("r")
        assert resumed.state.session_generation == 2
        assert not resumed.state.workspace["f"].available
        assert resumed.state.pending is None
        assert resumed.observation("obs-1").content == "4"
        assert resumed.observation("obs-2").status == "unknown"
        assert len(second.resume("r").state.trajectory) == 2


def test_stale_writer_cannot_overwrite_run(run, store):
    newer = store.resume("math")
    newer.apply(MemoryUpdate(new_subtasks=("current",)))
    with pytest.raises(StaleMemoryError):
        run.begin(cell())
    assert run.state.pending is None
    assert store.load("math") == newer.state


def test_isolation_and_final_answer_evidence(run, store):
    observed(run, "first")
    run.add_source("Study", "https://example.org")
    other = store.create("second", Task(objective="other"))
    with pytest.raises(KeyError):
        other.observation("obs-1")
    observed(other, "second")
    assert other.observation("obs-1").content == "second"
    assert run.observation("obs-1").content == "first"
    with pytest.raises(ValueError, match="Unknown evidence"):
        other.begin(
            AgentStep.model_validate(
                {
                    "action": {
                        "type": "final_answer",
                        "answer": "x",
                        "claims": [{"statement": "x", "evidence_ids": ["S1"]}],
                    }
                }
            )
        )
    with pytest.raises(sqlite3.IntegrityError):
        store.create("math", Task(objective="overwrite"))


def test_context_budget_and_recall(run):
    observed(run, "A" * 10000, workspace=[variable()])
    run.apply(MemoryUpdate(new_hypotheses=("h",)))
    run.apply(
        MemoryUpdate(
            new_knowledge=(KnowledgeDraft(statement="conclusion", depends_on=("K1",)),)
        )
    )
    builder = ContextBuilder(len)
    view = builder.build(run, 1800, references=["K2", "K2"])
    assert len(view) <= 1800
    assert view == builder.build(run, 1800, references=["K2"])
    assert view.count('"K2":') == 1
    assert '"K1":' in view
    assert '"workspace:f"' in view
    records = {k: v for line in view.splitlines() for k, v in json.loads(line).items()}
    assert records["obs-1"]["truncated"]
    assert len(run.observation("obs-1").content) == 10000
    run.reset_workspace()
    assert '"workspace:f"' not in builder.build(run, 1800)
    with pytest.raises(ValueError, match="budget"):
        builder.build(run, 1)
    with pytest.raises(ValueError, match="budget"):
        builder.build(run, 1800, references=["obs-1"])
    with pytest.raises(KeyError):
        builder.build(run, 500, references=["K3"])


def test_context_recency_and_focus(run):
    for i in range(4):
        observed(run, str(i))
    run.add_subtask("current")
    run.set_subtask("T1", "in_progress")
    builder = ContextBuilder()
    view = builder.build(run, 2048, recent_steps=1)
    assert '"T1":' in view
    assert '"step-4":' in view
    assert '"step-3":' not in view
    recalled = builder.build(run, 2048, references=["obs-1"], recent_steps=0)
    assert '"obs-1":' in recalled
    assert '"obs-4":' not in recalled


def test_commit_failure_rolls_back_history_and_keeps_pending_action(tmp_path):
    path = tmp_path / "failure.sqlite3"
    with MemoryStore(path) as db:
        run = db.create("r", Task(objective="x"))
        number = run.begin(cell())
        before = run.state
        conn = sqlite3.connect(path)
        try:
            conn.execute("""
                CREATE TRIGGER fail_step BEFORE INSERT ON memory_steps
                BEGIN SELECT RAISE(ABORT, 'write failed'); END
            """)
            result = Observation(status="success", content="4")
            with pytest.raises(sqlite3.IntegrityError, match="write failed"):
                run.record(number, result)
            assert run.state == db.load("r") == before
            with pytest.raises(KeyError):
                run.observation("obs-1")
            conn.execute("DROP TRIGGER fail_step")
            run.record(number, result)
            assert db.load("r").trajectory[0].step_id == 1
        finally:
            conn.close()


def test_context_retains_disputed_claim_and_linked_source(run):
    source = run.add_source("Test", "https://example.org", ["degree four"])
    observed(run)
    run.apply(
        MemoryUpdate(
            new_knowledge=(KnowledgeDraft(statement="degree 4", evidence_ids=(source.id,)),),
            failed_approaches=[
                {
                    "approach": "sampling",
                    "reason": "ambiguous",
                    "category": "inconclusive",
                }
            ],
        )
    )
    check(run, "K1", "passed", source.id)
    check(run, "K1", "failed", "obs-1")
    output = ContextBuilder().build(run, 4096, references=["obs-1", "step-1"])
    records = {k: v for line in output.splitlines() for k, v in json.loads(line).items()}
    assert records["K1"]["status"] == "disputed"
    assert records["S1"]["excerpts"] == ["degree four"]
    assert records["F1"]["reason"] == "ambiguous"
    assert records["check-1"]["outcome"] == "passed"
    assert records["check-2"]["outcome"] == "failed"


def test_bounded_observation_retains_start_and_end_without_changing_evidence(run):
    original = "header" + "測" * 5000 + "tail"
    observed(run, original)
    builder = ContextBuilder()
    output = builder.build(run, 800)
    assert len(output.encode()) <= 800
    assert "header" in output and "tail" in output
    assert '"truncated":true' in output
    assert run.observation("obs-1").content == original
    assert '"truncated":true' in builder.build(run, 250)
    with pytest.raises(ValueError, match="negative"):
        builder.build(run, 300, recent_steps=-1)


def test_focus_and_workspace_guards(run, store):
    with pytest.raises(KeyError):
        store.load("missing")
    run.apply(MemoryUpdate(new_subtasks=("one", "two")))
    run.set_subtask("T1", "in_progress")
    with pytest.raises(ValueError, match="Another subtask"):
        run.set_subtask("T2", "in_progress")
    with pytest.raises(ValueError, match="future"):
        observed(run, workspace=[variable().model_copy(update={"created_at_step": 2})])


def test_lost_session_invalidates_workspace_with_observation(run, store):
    observed(run, workspace=[variable()])
    number = run.begin(cell())
    step = run.record(
        number, Observation(status="timeout", content="Session stopped"), session_lost=True
    )
    assert step.session_generation == 1
    saved = store.load("math")
    assert saved.session_generation == 2
    assert saved.workspace["f"].available is False
    assert run.observation(step.observation_id).status == "timeout"
    assert saved == run.state
