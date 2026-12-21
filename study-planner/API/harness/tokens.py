"""Token usage and cost per model call and per turn, from response.usage."""
from dataclasses import dataclass, field

from shared.config import PRICES_PER_MTOK
from shared.log import log


@dataclass
class TurnUsage:
    input: int = 0
    cache_read: int = 0
    cache_write: int = 0
    output: int = 0
    model_calls: int = 0
    calls: list[dict] = field(default_factory=list)

    def add(self, usage, label: str = "call") -> dict:
        """Record one response.usage. Missing cache fields count as 0."""
        call = {
            "input": usage.input_tokens or 0,
            "cache_read": getattr(usage, "cache_read_input_tokens", 0) or 0,
            "cache_write": getattr(usage, "cache_creation_input_tokens", 0) or 0,
            "output": usage.output_tokens or 0,
        }
        call["cost_usd"] = cost(call)
        for key in ("input", "cache_read", "cache_write", "output"):
            setattr(self, key, getattr(self, key) + call[key])
        self.model_calls += 1
        self.calls.append({"label": label, **call})
        log(__file__, f"{label} #{self.model_calls}: in={call['input']} cache_read={call['cache_read']} "
                      f"cache_write={call['cache_write']} out={call['output']} ${call['cost_usd']:.4f}")
        return call

    @property
    def prompt_tokens(self) -> int:
        """Everything the model read on the last call: the size of the context window in use."""
        if not self.calls:
            return 0
        last = self.calls[-1]
        return last["input"] + last["cache_read"] + last["cache_write"]

    def tokens(self) -> dict:
        return {"input": self.input, "cache_read": self.cache_read,
                "cache_write": self.cache_write, "output": self.output}

    def cost_usd(self) -> float:
        return cost(self.tokens())

    def cache_pct(self) -> float:
        all_input = self.input + self.cache_read + self.cache_write
        return round(100 * self.cache_read / all_input, 1) if all_input else 0.0

    def summary(self) -> None:
        log(__file__, f"turn total: {self.model_calls} calls, ${self.cost_usd():.4f}, cache {self.cache_pct()}%")


def cost(tokens: dict) -> float:
    """USD for one set of token counts, at the prices in shared/config.py."""
    return round(sum(tokens[k] * PRICES_PER_MTOK[k] for k in ("input", "cache_read", "cache_write", "output"))
                 / 1_000_000, 6)
