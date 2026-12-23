import argparse
import asyncio
import os
import sys
from pathlib import Path

from openai import AsyncOpenAI

from src.loop import AgentLoop, Budget, OpenAIModel, RunRequest
from src.memory import MemoryStore


async def main(*, stream: bool = True):
    Path("data").mkdir(exist_ok=True)
    async with AsyncOpenAI() as client:
        with MemoryStore("data/runs.sqlite3") as store:
            model = OpenAIModel(client, os.environ["OPENAI_MODEL"])
            loop = AgentLoop(model, store, stream=sys.stderr if stream else None)
            request = RunRequest(
                objective="Find all real roots of x^4 - 5*x^2 + 4 and justify completeness.",
                constraints=("Use exact rational arithmetic.",),
                required_outputs=("Roots", "Completeness"),
                limits=Budget(max_model_calls=8),
            )
            result = await loop.run(request)
            print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-stream", action="store_true", help="Print only the final JSON")
    asyncio.run(main(stream=not parser.parse_args().no_stream))
