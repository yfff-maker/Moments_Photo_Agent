import asyncio
import logging
from typing import Awaitable, Callable, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")


async def run_with_retry(
    fn: Callable[[], Awaitable[T]],
    *,
    timeout: float = 20.0,
    max_retries: int = 2,
    base_delay: float = 0.5,
    operation_name: str = "vlm_call",
) -> T:
    """Wrap an async external VLM/API call with timeout and exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return await asyncio.wait_for(fn(), timeout=timeout)
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries:
                logger.error("%s failed after %d attempts: %s", operation_name, attempt + 1, exc)
                raise
            delay = base_delay * (2**attempt)
            logger.warning(
                "%s failed (attempt %d/%d): %s; retrying in %.2fs",
                operation_name,
                attempt + 1,
                max_retries + 1,
                exc,
                delay,
            )
            await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc
