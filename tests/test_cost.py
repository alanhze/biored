"""Cost formulas: known usage records give known dollar figures (no API calls)."""
import pytest

from biored.cost import billable_seconds, encoder_per_1k, request_cost

SONNET = {"input": 2.0, "output": 10.0, "cache_write_5m": 2.5, "cache_write_1h": 4.0, "cache_read": 0.1}
WRITE_1H = {"input_tokens": 1000, "output_tokens": 500, "cache_creation_input_tokens": 3000,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 3000}}
READ = {"input_tokens": 1000, "output_tokens": 500, "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 3000}
CLOUD_RUN = {"vcpu_s": 0.000024, "gib_s": 0.0000025, "request": 0.40 / 1e6}


def test_known_values():
    assert request_cost(WRITE_1H, SONNET, batch=False) == pytest.approx((1000 * 2 + 3000 * 4 + 500 * 10) / 1e6)
    assert request_cost(READ, SONNET, batch=False) == pytest.approx((1000 * 2 + 3000 * 0.1 + 500 * 10) / 1e6)


def test_batch_halves():
    for u in (WRITE_1H, READ):
        assert request_cost(u, SONNET, batch=True) == pytest.approx(request_cost(u, SONNET, batch=False) / 2)


def test_write_ttl_without_breakdown():
    u = {k: v for k, v in WRITE_1H.items() if k != "cache_creation"}
    assert request_cost(u, SONNET, False, unknown_write_ttl="1h") == request_cost(WRITE_1H, SONNET, False)
    assert request_cost(u, SONNET, False) == pytest.approx((1000 * 2 + 3000 * 2.5 + 500 * 10) / 1e6)


def test_no_cache_is_dearer_over_a_run():
    # one cache write pays more than plain input, so compare a whole run: 1 write, 399 reads
    run = [WRITE_1H] + [READ] * 399
    cached = sum(request_cost(u, SONNET, True) for u in run)
    plain = sum(request_cost(u, SONNET, True, cache=False) for u in run)
    assert plain > cached


def test_cloud_run():
    assert billable_seconds([0.31, 0.2, 0.05]) == pytest.approx((0.4 + 0.2 + 0.1) / 3)
    assert encoder_per_1k(0.3, CLOUD_RUN) == pytest.approx(1000 * (0.3 * (0.000024 + 2 * 0.0000025) + 0.4e-6))
