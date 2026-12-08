"""Request parameters and step events shared by native and experimental engines."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SamplingParams:
    max_new_tokens: int = 64
    temperature: float = 0.
    top_k: int = 0
    top_p: float = 1.
    seed: int = 0
    ignore_eos: bool = False
    stop_token_ids: tuple = ()

    def __post_init__(self):
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if (type(self.temperature) not in (int, float) or not math.isfinite(self.temperature)
                or self.temperature < 0 or type(self.top_p) not in (int, float) or not 0 < self.top_p <= 1):
            raise ValueError("expected temperature >= 0 and 0 < top_p <= 1")
        if type(self.top_k) is not int or self.top_k < 0 or type(self.seed) is not int:
            raise ValueError("top_k must be a nonnegative integer and seed an integer")
        if not -(2**63) <= self.seed < 2**64 or type(self.ignore_eos) is not bool:
            raise ValueError("invalid seed or ignore_eos flag")
        if not isinstance(self.stop_token_ids, (list, tuple)) or any(type(t) is not int for t in self.stop_token_ids):
            raise ValueError("stop_token_ids must contain integer token IDs")


@dataclass(frozen=True)
class StepOutput:
    request_id: int
    token_ids: list
    finish_reason: str | None
