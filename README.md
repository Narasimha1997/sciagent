# sciagent

sciagent is an experimental CodeAct agent for mathematical research and scientific computing with formal verification built-in. Supports planning, sandboxed code execution powered by `llm-sandbox`, web search plugin for knowledge discovery and persistent context memory.

## Try it

You'll need Python 3.11+, uv, and Docker running locally on Linux. Set `OPENAI_API_KEY` and `OPENAI_MODEL` for a model that supports structured output through the Responses API.

```sh
uv sync --locked
docker build -t agent-math-sandbox:local src/sandbox/runtime
uv run python main_test.py
```

The [example](main_test.py) asks for all real roots of `x⁴ − 5x² + 4` and an explanation of why the list is complete. Edit `RunRequest` to try another problem.

Progress goes to stderr and the final JSON goes to stdout. See the [loop guide](src/loop/README.md) for budgets, recovery, and console options.
