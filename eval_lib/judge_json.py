"""Ask an LLM judge for JSON, with one repair retry when the reply does not parse.

Every metric that parses a JSON verdict from its judge goes through
:func:`ask_judge_json`. When the reply cannot be parsed (even after the
repairs in :func:`eval_lib.utils.extract_json_block`) or has the wrong shape,
the judge is asked exactly once more, with the parse error and its previous
reply, to return the corrected JSON. A second failure raises
:class:`JudgeJSONError`.

The caller passes its own ``chat_complete`` as ``complete``. Metrics import
``chat_complete`` by name and tests patch that name in each metric's module,
so the helper must call whatever the metric module holds at call time.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Awaitable, Callable, List, Optional, Tuple, Type, Union

from eval_lib.utils import extract_json_block

logger = logging.getLogger(__name__)

# How much of the broken reply is echoed back to the judge in the retry.
MAX_ECHO_CHARS = 4000

ExpectType = Union[Type, Tuple[Type, ...], None]
CompleteFn = Callable[..., Awaitable[Tuple[Optional[str], Optional[float]]]]


class JudgeJSONError(RuntimeError):
    """The judge's reply did not parse as the expected JSON, even after a retry."""

    def __init__(self, message: str, *, errors: List[str], replies: List[Optional[str]]):
        super().__init__(message)
        self.errors = errors
        self.replies = replies


def _type_name(expect: ExpectType) -> str:
    names = {list: "array", dict: "object", str: "string", int: "number", float: "number"}
    types = expect if isinstance(expect, tuple) else (expect,)
    return " or ".join(names.get(t, getattr(t, "__name__", str(t))) for t in types if t is not None)


def parse_judge_json(
    text: Optional[str],
    expect: ExpectType = None,
    validate: Optional[Callable[[Any], None]] = None,
) -> Any:
    """Parse a judge reply; raise ValueError/TypeError/KeyError when it is unusable."""
    if text is None:
        raise ValueError("the judge returned no text")
    if not isinstance(text, str):
        raise ValueError(f"the judge returned {type(text).__name__}, not text")
    data = json.loads(extract_json_block(text))
    if expect is not None and not isinstance(data, expect):
        raise ValueError(f"expected a JSON {_type_name(expect)}, got {type(data).__name__}")
    if validate is not None:
        validate(data)
    return data


def list_of_objects(data: Any) -> None:
    """``validate`` helper: every element of a JSON array must be an object."""
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"element {i} is a {type(item).__name__}, expected an object")


def list_of_objects_with(*keys: str) -> Callable[[Any], None]:
    """``validate`` helper: an array of objects that all have *keys*."""

    def check(data: Any) -> None:
        list_of_objects(data)
        for i, item in enumerate(data):
            missing = [k for k in keys if k not in item]
            if missing:
                raise ValueError(f"element {i} has no {', '.join(repr(k) for k in missing)}")

    return check


def object_with(*keys: str) -> Callable[[Any], None]:
    """``validate`` helper: an object that has *keys*."""

    def check(data: Any) -> None:
        missing = [k for k in keys if k not in data]
        if missing:
            raise ValueError(f"the object has no {', '.join(repr(k) for k in missing)}")

    return check


def _retry_prompt(prompt: str, reply: str, error: str) -> str:
    shown = reply if len(reply) <= MAX_ECHO_CHARS else reply[:MAX_ECHO_CHARS] + "\n...(truncated)"
    return (
        f"{prompt}\n\n"
        "---\n"
        f"Your previous reply could not be parsed as JSON: {error}\n"
        f"Previous reply:\n{shown}\n\n"
        "Reply again with ONLY the corrected JSON (same content and structure), "
        "with no text before or after it."
    )


async def ask_judge_json(
    complete: CompleteFn,
    model: Any,
    prompt: str,
    *,
    temperature: float = 0.0,
    expect: ExpectType = None,
    validate: Optional[Callable[[Any], None]] = None,
) -> Tuple[Any, float, str]:
    """Send *prompt* to the judge and return ``(data, cost, raw_text)``.

    ``expect`` is the required top-level JSON type (``list`` / ``dict``);
    ``validate`` may raise ValueError/TypeError/KeyError for a wrong shape.
    Either failure triggers the single retry. ``cost`` is the sum over both
    calls; ``raw_text`` is the reply that parsed.

    The retry is one user message (the original prompt + the error + the
    previous reply), so a custom client that only reads one message still
    sees the whole request.
    """
    text, cost = await complete(
        model, messages=[{"role": "user", "content": prompt}], temperature=temperature
    )
    total = cost or 0.0
    try:
        return parse_judge_json(text, expect, validate), total, text or ""
    except (ValueError, TypeError, KeyError) as e:  # JSONDecodeError is a ValueError
        first_error = f"{type(e).__name__}: {e}"

    logger.warning("Judge reply is not valid JSON (%s); retrying once.", first_error)
    retry_text, retry_cost = await complete(
        model,
        messages=[{"role": "user", "content": _retry_prompt(prompt, text or "", first_error)}],
        temperature=temperature,
    )
    total += retry_cost or 0.0
    try:
        return parse_judge_json(retry_text, expect, validate), total, retry_text or ""
    except (ValueError, TypeError, KeyError) as e:
        second_error = f"{type(e).__name__}: {e}"
        raise JudgeJSONError(
            "The judge did not return valid JSON after one retry. "
            f"First reply: {first_error}. Retry: {second_error}.\n"
            f"Last reply:\n{retry_text}",
            errors=[first_error, second_error],
            replies=[text, retry_text],
        ) from e
