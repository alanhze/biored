"""Dollar cost from the token counts the API reports, and the Cloud Run cost of the encoder.

Claude prices come from the `prices:` block of configs/frontier_arms.yaml (USD per million tokens,
standard rates). The Batch API halves every line and stacks with caching. Thinking tokens are
billed as output and are already inside output_tokens.
"""
from __future__ import annotations

import math
from pathlib import Path

import yaml


def load_prices(path: str = "configs/frontier_arms.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())["prices"]


def request_cost(u: dict, p: dict, batch: bool, cache: bool = True, unknown_write_ttl: str = "5m") -> float:
    """USD for one request. `u` is message.usage.model_dump(); `p` one model's prices.

    cache=False prices the same call as if nothing were cached: every cached token becomes a
    plain input token. unknown_write_ttl decides how cache writes are priced when the usage
    record has no 5m/1h breakdown (batch runs here write 1-hour entries).
    """
    read = u.get("cache_read_input_tokens") or 0
    write = u.get("cache_creation_input_tokens") or 0
    split = u.get("cache_creation") or {}
    if split:
        w1h = split.get("ephemeral_1h_input_tokens") or 0
        w5m = split.get("ephemeral_5m_input_tokens") or (write - w1h)
    else:
        w1h, w5m = (write, 0) if unknown_write_ttl == "1h" else (0, write)
    if cache:
        usd = (u["input_tokens"] * p["input"] + w5m * p["cache_write_5m"] + w1h * p["cache_write_1h"]
               + read * p["cache_read"] + u["output_tokens"] * p["output"]) / 1e6
    else:
        usd = ((u["input_tokens"] + write + read) * p["input"] + u["output_tokens"] * p["output"]) / 1e6
    return usd * (0.5 if batch else 1.0)


def billable_seconds(server_seconds: list[float]) -> float:
    """Mean billable time per request: each request rounded up to the next 0.1 s (conservative)."""
    return sum(math.ceil(s * 10 - 1e-9) / 10 for s in server_seconds) / len(server_seconds)


def encoder_per_1k(billable_s: float, rates: dict, vcpu: float = 1, gib: float = 2) -> float:
    """USD per 1,000 abstracts on Cloud Run, request-based billing, concurrency 1."""
    return 1000 * (billable_s * (vcpu * rates["vcpu_s"] + gib * rates["gib_s"]) + rates["request"])
