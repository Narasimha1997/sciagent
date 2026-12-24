# Build from the repository root: docker compose -f docker/compose.yaml build
FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.26 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
ENV UV_COMPILE_BYTECODE=1
RUN uv sync --locked --no-dev --extra tokenizer --no-install-project
COPY src ./src
RUN useradd --uid 1000 app && install -d -o app -g app -m 700 data
USER app
# Keep the downloaded tokenizer in the data volume so later starts don't fetch it again.
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 TIKTOKEN_CACHE_DIR=/app/data/tokenizer
EXPOSE 8765
CMD ["python", "-m", "src.server", "--host", "0.0.0.0"]
