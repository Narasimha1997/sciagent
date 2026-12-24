import asyncio
import sqlite3
from time import monotonic

import pytest

from src.memory import MemoryStore
from src.types.actions import AgentStep, Claim, ExecuteCode, VerifyClaim
from src.types.memory import KnowledgeDraft, MemoryUpdate, Task
from src.types.observations import Observation
from src.verif import Verifier


@pytest.fixture
def memory():
    with MemoryStore() as store:
        run = store.create("review", Task(objective="Check a result"))
        observe(run, "value: 1.0000000001\nweights = [0.25, 0.75]\namount 1.234e4")
        yield run


def observe(memory, content, **kwargs):
    step = AgentStep(action=ExecuteCode(type="execute_code", code="print(result)"))
    number = memory.begin(step)
    memory.record(number, Observation(status="success", content=content, **kwargs))


def claim(text, *refs, assumptions=()):
    return Claim(statement=text, evidence_ids=refs or ("obs-1",), assumptions=assumptions)


def assess(memory, *claims, **kwargs):
    pairs = asyncio.run(Verifier(**kwargs).assess(memory, claims))
    return [result for _, result in pairs]


def test_closed_and_symbolic_recomputation(memory):
    checks = assess(
        memory,
        claim("1/3 + 2/3 = 1"),
        claim("0.1 + 0.2 = 0.3"),
        claim("sqrt(2) ~= 1.414213562"),
        claim("exp(0) ~= 1.01"),
        claim("identity: (x+y)^2 = x^2+2*x*y+y^2"),
        claim("identity: x^2=x"),
        claim("identity: x^2=x", assumptions=("x is 0 or 1",)),
        claim("2+2=5"),
    )
    assert [c.outcome for c in checks] == [
        "passed",
        "passed",
        "passed",
        "failed",
        "passed",
        "failed",
        "inconclusive",
        "failed",
    ]
    assert checks[2].method == "numerical" and "atol" in checks[2].details
    assert checks[4].method == "symbolic"
    assert "Counterexample" in checks[5].details and "-1" in checks[5].details
    assert "residual -1" in checks[-1].details


def test_unsupported_math_never_executes_or_proves_a_claim(memory, tmp_path):
    marker = tmp_path / "marker"
    results = assess(
        memory,
        claim(f"identity: __import__('pathlib').Path('{marker}').touch()=1"),
        claim("identity: x/x = 1"),
        claim("1/0=0"),
        claim("sqrt(-1) ~= 0"),
        claim("identity: (x+1)^100000000 = x"),
        claim("identity: a.b() = 1"),
    )
    assert all(c.outcome == "inconclusive" for c in results)
    assert not marker.exists()


def test_thresholds_shapes_and_conflicting_observations(memory):
    observe(memory, "weights: [0.9, 0.1]\nvalue = 1.0000000001")
    observe(memory, "value: 75", truncated=True)
    checks = assess(
        memory,
        claim("weights: [0.25, 0.75]"),
        claim("weights: [0.25, 0.75]", "obs-1", "obs-2"),
        claim("weights: [0.25]"),
        claim("value: 1"),
        claim("amount: 12340"),
        claim("value: 75", "obs-3"),
        claim("amount: NaN"),
        claim("confidence: 0.9"),
    )
    assert [r.outcome for r in checks] == [
        "passed",
        "failed",
        "failed",
        "passed",
        "passed",
        "inconclusive",
        "inconclusive",
        "inconclusive",
    ]
    assert "obs-2" in checks[1].details
    assert checks[1].evidence_ids == ("obs-1", "obs-2")
    (exact,) = assess(memory, claim("value: 1"), absolute=0, relative=0)
    assert exact.outcome == "failed"


def test_literal_source_coverage_does_not_endorse_substrings(memory):
    source = memory.add_source(
        "Data", "https://example.org", ["The effect is not positive. Units are meters."]
    )
    matches = assess(
        memory,
        claim("Units are   meters.", source.id),
        claim("positive.", source.id),
        claim("Effect was negative.", source.id),
    )
    assert [c.outcome for c in matches] == ["passed", "inconclusive", "inconclusive"]
    assert matches[0].method == "source" and "Attribution only" in matches[0].details


def test_quotation_accepts_only_consecutive_complete_sentences(memory):
    source = memory.add_source(
        "Paper",
        "https://example.org",
        ["Clock Condition. If a  then b. It is not simple. End."],
    )
    expected = {
        "Clock Condition. If a then b.": "passed",
        '"If a then b."': "passed",
        "Clock Condition. It is not simple.": "inconclusive",
        "If a then b. It is": "inconclusive",
        "If a then b. Clock Condition.": "inconclusive",
    }
    results = assess(memory, *(claim(text, source.id) for text in expected))
    assert {t: r.outcome for t, r in zip(expected, results, strict=True)} == expected


def test_verified_claim_and_dependents_share_one_commit(memory):
    memory.apply(MemoryUpdate(new_hypotheses=("value: 12",)))
    memory.apply(
        MemoryUpdate(new_knowledge=(KnowledgeDraft(statement="derived", depends_on=("K1",)),))
    )
    item = claim("value: 12")
    (check,) = assess(memory, item)
    n = memory.begin(AgentStep(action=VerifyClaim(type="verify_claim", claim=item)))
    revision = memory.revision
    memory.record(
        n, Observation(status="rejected", content=check.details), checks=[(item, check)]
    )
    assert memory.revision == revision + 1
    assert [k.status for k in memory.state.knowledge.values()] == ["refuted", "disputed"]
    assert memory.state.verifications[0].knowledge_id == "K1"


def test_failed_observation_commit_rolls_back_verification(tmp_path):
    path = tmp_path / "runs.db"
    with MemoryStore(path) as store:
        memory = store.create("test", Task(objective="atomic"))
        observe(memory, "value: 4")
        item = claim("value: 4")
        (check,) = assess(memory, item)
        n = memory.begin(AgentStep(action=VerifyClaim(type="verify_claim", claim=item)))
        with sqlite3.connect(path) as db:
            db.execute("""CREATE TRIGGER fail_check BEFORE INSERT ON memory_steps
                         BEGIN SELECT RAISE(ABORT, 'stop'); END""")
        with pytest.raises(sqlite3.IntegrityError):
            memory.record(
                n, Observation(status="success", content="ok"), checks=[(item, check)]
            )
        assert not store.load("test").verifications
        assert not memory.state.knowledge and memory.state.pending


def test_label_conflict_requires_explicitly_different_assumptions(memory):
    verifier = Verifier()
    first = claim("area: 2")
    second = claim("area: 3")
    assert "Conflicting values" in verifier.conflict(memory.state, (first, second))
    third = claim("area: 3", assumptions=("radius changed",))
    assert verifier.conflict(memory.state, (first, third)) is None
    assert verifier.conflict(memory.state, (first, claim("area: 2.0000000001"))) is None


def test_worker_deadline_is_inconclusive(memory):
    (result,) = assess(memory, claim("1+1=2"), timeout=0.05)
    assert result.outcome == "inconclusive"
    assert "resource limit" in result.details


def test_standalone_verifier_requires_original_evidence(memory):
    with pytest.raises(ValueError, match="original"):
        assess(memory, claim("2+2=4", "obs-99"))
    with pytest.raises(ValueError, match="tolerances"):
        Verifier(absolute=float("nan"))


def test_printed_booleans_fractions_empty_lists_and_rounding(memory):
    observe(
        memory,
        "violations: []\nholds: True\ntotal: 1/3\npair: (1, 2)\n"
        "weights: [0.186324, 0.307196, 0.50648]\ncount: 4.3",
    )
    expected = {
        "violations: []": "passed",
        "violations: [1]": "failed",
        "holds: True": "passed",
        "holds: False": "failed",
        "holds: 1": "failed",
        "total: 1/3": "passed",
        "total: 1/4": "failed",
        "total: 0.333": "passed",
        "pair: [1, 2]": "passed",
        "weights: [0.186, 0.307, 0.506]": "passed",
        "weights: [0.187, 0.307, 0.506]": "failed",
        "weights: [0.1863240, 0.3071961, 0.5064800]": "failed",
        "count: 4": "failed",
        "total: 1/0": "inconclusive",
    }
    results = assess(memory, *(claim(text, "obs-2") for text in expected))
    assert {t: r.outcome for t, r in zip(expected, results, strict=True)} == expected
    rounded = results[list(expected).index("weights: [0.186, 0.307, 0.506]")]
    assert "rounded" in rounded.details


@pytest.fixture
def prose_memory():
    with MemoryStore() as store:
        run = store.create("prose", Task(objective="Check sentences"))
        observe(run, "capacity 0.5310044064107188\nerrors 7\nrate 0.0991033\ntotal 1234567")
        run.add_source(
            "Paper",
            "https://example.org",
            ["The longest chain serves as proof of the sequence of events. P=0.0009137"],
        )
        yield run


@pytest.mark.parametrize(
    ("text", "ref", "note"),
    [
        ("The capacity is 0.5310044064107188 bits per use.", "obs-1", "Found in obs-1"),
        ("The capacity is about 0.5310.", "obs-1", "0.5310"),
        ("The error rate was 9.91033%.", "obs-1", "9.91033"),
        ("It counted 1,234,567 events and 7 errors.", "obs-1", "Too short to confirm: 7"),
        ("For p = 0.1 it is 1 - 0.4689 = 0.5311 bits.", "obs-1", "1 - 0.4689 = 0.5311"),
        ("The table lists P=0.0009137 for z=5.", "S1", "Found in S1"),
        ("The table lists 9.137 × 10^-4.", "S1", "Found in S1"),
        (
            'It says "The longest chain serves as proof of the sequence of events."',
            "S1",
            "The quote appears in S1",
        ),
    ],
)
def test_sentences_are_partly_checked_and_never_pass(prose_memory, text, ref, note):
    check = assess(prose_memory, claim(text, ref))[0]
    assert (check.scope, check.outcome) == ("partial", "inconclusive")
    assert note in check.details


@pytest.mark.parametrize(
    "text",
    [
        "There were 7 errors.",
        "The capacity is 0.5319.",
        "The capacity is 0.5310044064107188, not 0.6123.",
        "In 1948 it had capacity.",
        "So 1 - 0.47 = 0.54 of the total.",
        "The value x2 + 1 = 5 holds, as does n - 1 + 2 = 5.",
        "Note 3 * 5 = 1 mod 7.",
        "It is 0.5 * 0.2 = 10% of it.",
        "Then 2 + 3 = 5n for the count.",
        'It says "The longest chain proves nothing about the sequence of events."',
    ],
)
def test_unmatched_or_ambiguous_sentences_stay_unchecked(prose_memory, text):
    check = assess(prose_memory, claim(text, "obs-1", "S1"))[0]
    assert (check.scope, check.outcome) == ("unsupported", "inconclusive")


def test_long_sentence_is_checked_quickly(prose_memory):
    start = monotonic()
    texts = ("1" * 5000, "(" * 5000, "1 + " * 2000 + "= 3", "0.12345 " * 900)
    assess(prose_memory, *(claim(text) for text in texts))
    assert monotonic() - start < 4


def test_labels_with_punctuation_match_printed_lines():
    with MemoryStore() as store:
        run = store.create("labels", Task(objective="Check labels"))
        observe(run, "paper_q_0.1_z_5: 0.0009136822\nH(p)= 0.4689956\nP(q=0.3, z=5): 0.1773523")
        checks = assess(
            run,
            claim("paper_q_0.1_z_5: 0.0009136822"),
            claim("H(p): 0.4689956"),
            claim("P(q=0.3, z=5): 0.1773523"),
            claim("paper_q_0.1_z_5: 0.0009136"),
            claim("paper_q_0x1_z_5: 0.0009136822"),
        )
    assert [c.outcome for c in checks] == [
        "passed",
        "passed",
        "passed",
        "failed",
        "inconclusive",
    ]


def test_sentence_after_dropped_words_is_only_partly_checked():
    text = "We have proposed a system for electronic transactions without trust."
    with MemoryStore() as store:
        run = store.create("heading", Task(objective="Check a sentence"))
        run.add_source("Paper", "https://example.org", [f"It ends. Conclusion {text} More."])
        check = assess(run, claim(text, "S1"))[0]
    assert (check.scope, check.outcome) == ("partial", "inconclusive")
    assert "part of a longer sentence" in check.details
