from typing import Literal

from src.context.budget import Pressure, TokenCounter
from src.types.memory import Record


class Message(Record):
    role: Literal["system", "user", "assistant"]
    content: str


class ModelContext(Record):
    messages: tuple[Message, ...]
    input_tokens: int
    pressure: Pressure
    compactions: int

    def as_input(self) -> list[dict[str, str]]:
        return [{"role": msg.role, "content": msg.content} for msg in self.messages]


class Conversation:
    def __init__(self, prefix: tuple[Message, ...], count: TokenCounter):
        self.prefix = prefix
        self.count = count
        self.messages = list(prefix)
        self.tokens = self.cost(*prefix)

    def cost(self, *messages: Message) -> int:
        return sum(self.count(message.model_dump_json()) + 1 for message in messages)

    def extend(self, additions: "Conversation") -> None:
        self.messages.extend(additions.messages)
        self.tokens += additions.tokens

    def append(self, *messages: Message) -> None:
        self.tokens += self.cost(*messages)
        self.messages.extend(messages)
