from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field, PositiveFloat, PositiveInt

from src.types.memory import Record, Text

MIB = 1024**2


class SandboxConfig(Record):
    model_config = ConfigDict(allow_inf_nan=False)

    image: Text = "agent-math-sandbox:local"
    storage_root: Path = Path("data/runs")
    cpu_limit: PositiveFloat = 2
    memory_limit_mb: PositiveInt = 4096
    disk_limit_mb: int = Field(default=2048, ge=32)
    process_limit: PositiveInt = 128
    execution_timeout: PositiveFloat = 60
    startup_timeout: PositiveFloat = 120
    idle_timeout: PositiveFloat = 600
    run_timeout: PositiveFloat = 600
    cleanup_timeout: PositiveFloat = 15
    max_code_bytes: PositiveInt = 256 * 1024
    max_output_chars: PositiveInt = 16_000
    max_output_bytes: PositiveInt = 32 * 1024
    max_artifact_size_mb: PositiveInt = 20
    max_total_artifact_size_mb: PositiveInt = 50
    max_artifacts: PositiveInt = 32
    network_enabled: Literal[False] = False
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
