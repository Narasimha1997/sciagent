# Claim verification

The loop checks each final claim after evidence validation and the task-specific
reviewer. To check a candidate before answering, send a `verify_claim` action.
It costs one tool call. Final review uses no additional model or tool calls.

```json
{
  "type": "verify_claim",
  "claim": {
    "statement": "identity: (x + 1)^2 = x^2 + 2*x + 1",
    "assumptions": [],
    "evidence_ids": ["obs-1"]
  }
}
```

Use the original successful calculation or source IDs in the final answer.
A verification observation cannot serve as its own evidence.

## Supported statements

| Statement | Check |
| --- | --- |
| `1/3 + 2/3 = 1` | Independently recompute the exact difference with SymPy. Decimal literals are rationals. |
| `sqrt(2) ~= 1.41421356237` | Recompute at 50 digits and compare the absolute residual with the configured tolerance. |
| `identity: (x+y)^2=x^2+2*x*y+y^2` | Expand the difference as a real polynomial. On failure look for a small integer counterexample. |
| `weights: [0.25, 0.75]` or `total: 4` | Compare each component against lines with the same label in the cited successful, complete sandbox outputs. |
| One or more complete, consecutive sentences from a source | Check literal attribution against the saved snippet or passage, normalizing whitespace. |

Labeled values can be numbers, fractions such as `1/3`, `True` or `False`, and
lists or tuples of them, including empty lists. A decimal in the claim also
matches a printed value that rounds to it at the stated number of places. For
example `0.186` matches `0.186324`. An integer claim gets no rounding allowance.

The numerical test accepts `abs(a-b) <= max(atol, rtol * max(abs(a), abs(b)))`.
The host controls both tolerances. Printed values verify transcription.
A source match establishes what the source said. Neither check establishes
the correctness of the original calculation or the truth of a publication.
The loop rejects conflicting values under the same label and assumptions.

The arithmetic worker accepts a restricted expression grammar. It builds
SymPy objects from a validated syntax tree. It accepts arithmetic, literal
integer powers from 1 to 12 and real-valued `sqrt`, `log`, `exp`, `sin` and
`cos` of closed expressions. Identities use single-letter variables with
constant denominators. The worker runs in a separate Linux process with
memory, CPU and wall-clock limits. It cannot establish a theorem about an
arbitrary function, parse LaTeX, or interpret natural-language assumptions.
A failed identity under additional assumptions remains inconclusive until
the counterexample's applicability can be established.

## Claims written as sentences

When a claim is an ordinary sentence, the verifier looks for parts it can confirm:

- calculations such as `1 - 0.47 = 0.53`, recomputed and allowed to round to the stated decimals
- numbers with at least four significant digits that appear in the cited output or passage
- quotations of at least eight words that appear in the cited passage

If something matches and nothing it looked for is missing, the check has scope `partial`,
outcome `inconclusive` and details such as `Found in obs-4: 0.5310044`. It never counts as a
pass: finding a number doesn't show that the sentence describes it correctly. Short numbers
and years turn up by chance, so they are listed as too short to confirm or left out.
A calculation that doesn't match keeps the claim unverified but doesn't reject the answer,
because the text around it can change its meaning, as in `3 * 5 = 1 mod 7`.

## One rewrite

With `LoopPolicy(revise_claims=True)`, which the web server and `main_test.py` use, an
otherwise acceptable answer is returned once if fewer than half of its claims passed and
the verifier can say how to rewrite them, for example
`Claim 4: use 'capacity: 0.5310044' (obs-5).` The second answer goes through ordinary
review. Only lines that state the
same result are suggested. Claims about sources are left alone, so that the model doesn't
swap them for unrelated sentences that happen to be checkable. This costs one model call. It is skipped near the end of the budget, and when a
cost limit is set.

## Review policy

```python
from src.loop import AgentLoop, LoopPolicy

policy = LoopPolicy(
    absolute_tolerance=1e-9,
    relative_tolerance=1e-9,
    verification_timeout=6,
    require_verified_claims=True,
)
loop = AgentLoop(model, store, policy=policy)
```

- Failed checks and inconclusive arithmetic or identity checks return a
  correction to the model. The loop rejects claims
  that repeat a refuted or disputed statement.
- By default, cited prose can pass ordinary review while remaining unverified.
  The run then ends as `completed_unverified`.
  Use `--strict-verification` or the policy above to require a passing check
  for every submitted claim. This applies to the structured claims. Use a
  task-specific checker to enforce coverage of the question and answer text.
- The controller commits check results and the action observation together.
  Explicit checks and strict reviews retain inconclusive records. Ordinary
  final reviews skip unsupported prose and list it in `RunResult.unverified_claims`.
- `RunResult.verifications` includes the method, scope, outcome, evidence IDs,
  diagnostic, knowledge ID and step. Use `recall_memory` with `check-1` or
  `K1` to inspect records. Supported entries contribute to `findings`.
  Refuted dependencies invalidate downstream findings.

These checks do not constitute formal proof verification.
