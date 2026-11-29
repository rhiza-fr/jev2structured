"""jev's typed decision API, answered by any OpenAI-compatible structured-output endpoint.

Drop-in for ``jev``: the same ``@fn`` decorator, ``.map``, ``BaseModel`` class
form and ``decide`` / ``adecide`` functions, with the same field rules and the
same validated return models. Only the backend changes: the questions compiled
from the return model become a strict JSON schema sent as ``response_format``
to a chat-completions endpoint (OpenAI, vLLM, llama.cpp, Ollama, LM Studio, ...).

    import jev2structured as jev

    jev.configure(base_url="http://localhost:11434/v1", model="qwen3:8b", thinking=False)

    @jev.fn
    def triage(ticket: str) -> Triage:
        \"\"\"A customer support ticket:

        {{ ticket }}
        \"\"\"
        return triage.state()

Configuration comes from ``configure(...)`` or the environment:
``JEV2STRUCTURED_MODEL``, ``OPENAI_BASE_URL``, ``OPENAI_API_KEY``.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from typing import Any, ClassVar, Self, overload

import jev
from jev import AsyncJevFn, JevFn, builder, state_payload
from pydantic import BaseModel as _PydanticBaseModel
from typesafe_sdk import JSONContent

from jev2structured._client import MODEL_ENV, AsyncStructuredClient, StructuredClient
from jev2structured._schema import AnswerMode, StructuredOutputError

__all__ = [
    "MODEL_ENV",
    "AnswerMode",
    "AsyncJevFn",
    "AsyncStructuredClient",
    "BaseModel",
    "JevFn",
    "StructuredClient",
    "StructuredOutputError",
    "adecide",
    "builder",
    "configure",
    "decide",
    "fn",
    "state_payload",
]

_default_sync: StructuredClient = StructuredClient()
_default_async: AsyncStructuredClient = AsyncStructuredClient()


def configure(
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    reasoning: bool = False,
    thinking: bool | None = None,
    answers: AnswerMode = "labels",
    temperature: float | None = 0.0,
    system_prompt: str | None = None,
    completion_kwargs: dict[str, Any] | None = None,
) -> None:
    """Configure the default clients used when no ``client=`` is given.

    The defaults are reconfigured in place, so functions decorated before this
    call pick up the new settings too.
    """
    options: dict[str, Any] = {
        "model": model,
        "base_url": base_url,
        "api_key": api_key,
        "reasoning": reasoning,
        "thinking": thinking,
        "answers": answers,
        "temperature": temperature,
        "system_prompt": system_prompt,
        "completion_kwargs": completion_kwargs,
    }
    _default_sync.reconfigure(**options)
    _default_async.reconfigure(**options)


# ---------------------------------------------------------------------------
# @fn: jev.fn with a structured-output client by default
# ---------------------------------------------------------------------------


class _Decorator:
    """The configured ``@fn(...)`` form."""

    def __init__(
        self,
        model: str | None,
        client: StructuredClient | AsyncStructuredClient | None,
        bool_threshold: float | None,
    ) -> None:
        self._model = model
        self._client = client
        self._bool_threshold = bool_threshold

    @overload
    def __call__[**P, R: _PydanticBaseModel](self, func: Callable[P, R], /) -> JevFn[P, R]: ...
    @overload
    def __call__[**P, R: _PydanticBaseModel](
        self, func: Callable[P, Awaitable[R]], /
    ) -> AsyncJevFn[P, R]: ...
    def __call__(self, func: Callable[..., Any], /) -> Any:
        client = self._client
        if client is None:
            client = _default_async if inspect.iscoroutinefunction(func) else _default_sync
        return jev.fn(model=self._model, client=client, bool_threshold=self._bool_threshold)(func)


@overload
def fn[**P, R: _PydanticBaseModel](func: Callable[P, R], /) -> JevFn[P, R]: ...
@overload
def fn[**P, R: _PydanticBaseModel](func: Callable[P, Awaitable[R]], /) -> AsyncJevFn[P, R]: ...
@overload
def fn(
    func: None = None,
    /,
    *,
    model: str | None = None,
    client: StructuredClient | AsyncStructuredClient | None = None,
    bool_threshold: float | None = None,
) -> _Decorator: ...
def fn(
    func: Callable[..., Any] | None = None,
    /,
    *,
    model: str | None = None,
    client: StructuredClient | AsyncStructuredClient | None = None,
    bool_threshold: float | None = None,
) -> Any:
    """``jev.fn``, answered by a structured-output endpoint.

    Same semantics as ``jev.fn`` (docstring template, ``fn.state``, evaluated
    bodies, ``.map``); ``client`` defaults to the clients set by ``configure``.
    ``model`` names the endpoint's model.
    """
    decorator = _Decorator(model, client, bool_threshold)
    if func is not None:
        return decorator(func)
    return decorator


# ---------------------------------------------------------------------------
# decide / adecide / BaseModel
# ---------------------------------------------------------------------------


def _decider(
    cls: type[_PydanticBaseModel],
    *,
    is_async: bool,
    model: str | None,
    client: StructuredClient | AsyncStructuredClient | None,
    bool_threshold: float | None,
) -> Callable[[JSONContent], Any]:
    """A one-argument ``jev.fn`` returning ``cls``, whose body passes the state through.

    Built on jev's public decorator so field compilation, validation and
    coercion stay jev's.
    """
    if not (isinstance(cls, type) and issubclass(cls, _PydanticBaseModel)):
        raise TypeError(f"jev2structured.decide: expected a pydantic BaseModel subclass, got {cls!r}")
    if not cls.model_fields:
        raise TypeError(f"jev2structured.decide: {cls.__name__} declares no question fields")
    if model is None:
        model = getattr(cls, "__jev_model__", None)
    if bool_threshold is None:
        bool_threshold = getattr(cls, "__jev_bool_threshold__", None)

    if is_async:

        async def adecide_state(state: JSONContent) -> Any:
            return wrapped.state(state)

        target: Callable[..., Any] = adecide_state
    else:

        def decide_state(state: JSONContent) -> Any:
            return wrapped.state(state)

        target = decide_state

    target.__annotations__ = {"state": JSONContent, "return": cls}
    wrapped: Any = fn(model=model, client=client, bool_threshold=bool_threshold)(target)
    return wrapped


def decide[R: _PydanticBaseModel](
    state: JSONContent,
    cls: type[R],
    *,
    model: str | None = None,
    bool_threshold: float | None = None,
    client: StructuredClient | None = None,
) -> R:
    """Decide the fields of ``cls`` about ``state`` (``jev.decide`` semantics)."""
    decider = _decider(cls, is_async=False, model=model, client=client, bool_threshold=bool_threshold)
    return decider(state)


async def adecide[R: _PydanticBaseModel](
    state: JSONContent,
    cls: type[R],
    *,
    model: str | None = None,
    bool_threshold: float | None = None,
    client: AsyncStructuredClient | None = None,
) -> R:
    """The async form of ``decide``."""
    decider = _decider(cls, is_async=True, model=model, client=client, bool_threshold=bool_threshold)
    return await decider(state)


class BaseModel(jev.BaseModel):
    """``jev.BaseModel`` whose ``decide`` / ``adecide`` use the structured-output backend.

    Fields compile at class definition exactly as in jev (unsupported types
    raise at import). ``__jev_model__`` names the endpoint's model and
    ``__jev_bool_threshold__`` the bool threshold.
    """

    __jev_model__: ClassVar[str | None] = None

    @classmethod
    def decide(cls, state: JSONContent) -> Self:
        return decide(state, cls)

    @classmethod
    async def adecide(cls, state: JSONContent) -> Self:
        return await adecide(state, cls)
