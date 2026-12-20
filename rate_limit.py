"""Keep Gemini free-tier calls under the input-tokens-per-minute quota.

The free tier for Gemma allows 16,000 input tokens per model per minute
(GenerateContentInputTokensPerModelPerMinute-FreeTier). Three predictions run
concurrently with the same research text, so long prompts hit that limit and
every call fails with 429, which retries then make worse. This wraps
GeneralLlm.invoke for gemini/* models with a sliding 60-second budget so calls
wait instead of failing.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time

from forecasting_tools import GeneralLlm

logger = logging.getLogger(__name__)


def estimate_tokens(prompt) -> int:
    text = prompt if isinstance(prompt, str) else str(prompt)
    return int(len(text) / 3.2) + 300  # conservative: under-counting causes 429s


class SlidingTokenBudget:
    def __init__(self, tokens_per_minute: int) -> None:
        self.capacity = tokens_per_minute
        self.events: list[tuple[float, int]] = []
        self._lock: asyncio.Lock | None = None
        self._loop = None

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._loop is not loop:  # main.py calls asyncio.run more than once
            self._lock, self._loop = asyncio.Lock(), loop
        return self._lock

    async def acquire(self, tokens: int) -> None:
        while True:
            async with self._get_lock():
                now = time.monotonic()
                self.events = [(t, n) for t, n in self.events if now - t < 60]
                used = sum(n for _, n in self.events)
                if not self.events or used + tokens <= self.capacity:
                    self.events.append((now, tokens))
                    return
                wait = 60 - (now - self.events[0][0]) + 0.5
            logger.info(f"Gemini token budget: waiting {wait:.0f}s ({used}+{tokens} > {self.capacity}/min)")
            await asyncio.sleep(wait)


_budgets: dict[str, SlidingTokenBudget] = {}
_installed = False


def install(tokens_per_minute: int | None = None) -> None:
    global _installed
    if _installed:
        return
    cap = tokens_per_minute or int(os.getenv("GEMINI_TPM") or "13000")
    original = GeneralLlm.invoke

    async def limited_invoke(self, prompt, *args, **kwargs):
        model = str(getattr(self, "model", ""))
        if model.startswith("gemini/"):
            budget = _budgets.setdefault(model, SlidingTokenBudget(cap))  # quota is per model
            await budget.acquire(estimate_tokens(prompt))
        return await original(self, prompt, *args, **kwargs)

    GeneralLlm.invoke = limited_invoke
    _installed = True
