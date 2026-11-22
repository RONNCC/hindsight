"""Regression tests for vectorize-io/hindsight#6777.

When every LLM call of a retain fails with a transient error (429, 5xx, timeout, connection) the
payload is fine and the retain succeeds once the provider recovers. `extract_facts_from_text` used
to flatten that into a generic `RuntimeError`, so the worker spent its few retries on the outage
and marked the operation `failed` after ~4 minutes. It now raises `ProviderTransientError`, which
the engine passes to the poller untouched so the poller can defer it (see
`test_an_llm_outage_defers_without_spending_retries_and_fails_only_at_the_cap` in test_worker.py).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import httpx
import openai
import pytest

from hindsight_api.engine.llm_interface import (
    ProviderAuthError,
    ProviderRateLimitResetError,
    ProviderTransientError,
)
from hindsight_api.engine.memory_engine import _is_non_retryable_task_error
from hindsight_api.models import RequestContext
from hindsight_api.worker.exceptions import RetryTaskAt
from tests.test_content_policy_refusal_permanent import _run_extraction


def _status_error(status: int) -> openai.APIStatusError:
    request = httpx.Request("POST", "https://llm.example/v1/chat/completions")
    response = httpx.Response(status, request=request, json={"error": {"message": "slow down"}})
    cls = {
        401: openai.AuthenticationError,
        429: openai.RateLimitError,
        503: openai.InternalServerError,
    }.get(status, openai.APIStatusError)
    return cls(f"Error code: {status}", response=response, body=None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [_status_error(429), _status_error(503), TimeoutError("request timed out"), ConnectionResetError("reset")],
    ids=["429", "503", "timeout", "connection"],
)
async def test_an_outage_on_every_failed_chunk_raises_the_transient_type(error):
    with pytest.raises(ProviderTransientError) as excinfo:
        await _run_extraction({0: error, 1: error})

    assert excinfo.value.__cause__ is error
    assert "chunk 0" in str(excinfo.value)
    # Not a permanent failure: the worker must not mark it failed on first sight.
    assert _is_non_retryable_task_error(excinfo.value) is False


@pytest.mark.asyncio
async def test_quota_resets_on_every_chunk_keep_the_parking_until_the_reset():
    """Known reset times are handled by the quota path (parked until the reset), not this deferral."""
    soon = ProviderRateLimitResetError(retry_at=datetime.now(UTC) + timedelta(minutes=5), message="quota")
    later = ProviderRateLimitResetError(retry_at=datetime.now(UTC) + timedelta(hours=1), message="quota")

    with pytest.raises(ProviderRateLimitResetError) as excinfo:
        await _run_extraction({0: soon, 1: later})

    assert excinfo.value.retry_at == later.retry_at


@pytest.mark.asyncio
async def test_a_quota_reset_next_to_another_outage_is_deferred_not_failed():
    reset = ProviderRateLimitResetError(retry_at=datetime.now(UTC) + timedelta(minutes=5), message="quota")

    with pytest.raises(ProviderTransientError):
        await _run_extraction({0: reset, 1: _status_error(503)})


@pytest.mark.asyncio
async def test_one_chunk_with_a_different_error_keeps_the_generic_failure():
    """A chunk that fails for a reason an outage does not explain would fail again after recovery."""
    with pytest.raises(RuntimeError) as excinfo:
        await _run_extraction({0: _status_error(429), 1: RuntimeError("Fact extraction failed: no facts list")})

    assert not isinstance(excinfo.value, ProviderTransientError)


@pytest.mark.asyncio
async def test_a_rejected_credential_still_fails_permanently_next_to_an_outage():
    with pytest.raises(ProviderAuthError):
        await _run_extraction({0: _status_error(429), 1: _status_error(401)})


@pytest.mark.asyncio
async def test_the_engine_hands_an_outage_to_the_poller_without_spending_a_retry(memory, monkeypatch):
    """Turned into a counted `RetryTaskAt`, an outage would fail the retain once the retries ran out."""

    async def llm_down(_task_dict: object) -> None:
        raise ProviderTransientError("Fact extraction hit a transient LLM outage: 1/1 chunks failed")

    monkeypatch.setattr(memory, "_handle_batch_retain", llm_down)
    bank_id = f"test-llm-outage-{uuid.uuid4().hex[:8]}"
    await memory.ensure_bank_profile(bank_id, request_context=RequestContext(internal=True))

    for retry_count in (0, 99):
        with pytest.raises(ProviderTransientError) as excinfo:
            await memory.execute_task(
                {
                    "type": "batch_retain",
                    "bank_id": bank_id,
                    "contents": [{"content": "x"}],
                    "_retry_count": retry_count,
                }
            )
        assert not isinstance(excinfo.value, RetryTaskAt)
