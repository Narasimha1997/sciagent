# sciagent

sciagent is an experimental CodeAct agent for mathematical research and scientific computing with formal verification built-in. Supports planning, sandboxed code execution powered by `llm-sandbox`, web search, HTML and PDF retrieval and persistent context memory.

## Try it

You'll need Python 3.11+, uv, and Docker running locally on Linux. Set `OPENAI_API_KEY` and `OPENAI_MODEL` for a model that supports structured output through the Responses API.

```sh
uv sync --locked
docker build -t agent-math-sandbox:local src/sandbox/runtime
uv run python main_test.py
```

The [example](main_test.py) uses [DDGS](src/web/README.md) to find [Attention Is All You Need](https://arxiv.org/abs/1706.03762), reads the paper and then computes attention weights and outputs with and without scaling in the sandbox. A complete answer must cite a passage from the paper and the sandbox calculation.

For your own question, add `--web-search` to enable search and document retrieval. For code execution, build the [SageMath sandbox](src/sandbox/README.md) first.

```sh
uv run python main_test.py --web-search "Find the original BERT paper on arXiv and cite it."
```

Progress goes to stderr and the final JSON goes to stdout. See the [loop guide](src/loop/README.md) for budgets, recovery, and console options.
