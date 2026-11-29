"""TypeSafe clients whose ``system_one`` calls an OpenAI-compatible endpoint.

jev talks to Jev through ``TypeSafeClient.system_one`` / ``AsyncTypeSafeClient.system_one``
and only reads the returned ``SystemOneResponse``. These subclasses keep that
contract and answer the questions with a chat-completions structured-output
call instead, so every jev entry point (``@jev.fn(client=...)``, ``.map``)
works unchanged against any OpenAI-compatible server.
"""

from __future__ import annotations

import asyncio
import os
import weakref
from collections.abc import Mapping
from typing import Any

from openai import AsyncOpenAI, OpenAI
from typesafe_sdk import (
    AsyncTypeSafeClient,
    Question,
    SystemOneResponse,
    TypeSafeClient,
)

from jev2structured._schema import AnswerMode, Plan, decode_answers, plan_request

__all__ = ["MODEL_ENV", "AsyncStructuredClient", "StructuredClient"]

MODEL_ENV = "JEV2STRUCTURED_MODEL"
# Jev model names mean nothing to other endpoints; treat them as "use the default".
_JEV_MODEL_PREFIX = "jev-"


class _Settings:
    """Configuration shared by the sync and async clients."""

    def __init__(
        self,
        *,
        model: str | None,
        base_url: str | None,
        api_key: str | None,
        reasoning: bool,
        thinking: bool | None,
        answers: AnswerMode,
        temperature: float | None,
        system_prompt: str | None,
        completion_kwargs: Mapping[str, Any] | None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.reasoning = reasoning
        self.thinking = thinking
        self.answers: AnswerMode = answers
        self.temperature = temperature
        self.system_prompt = system_prompt
        self.completion_kwargs = dict(completion_kwargs or {})

    def resolve_model(self, requested: str | None) -> str:
        """Per-call model > client model > $JEV2STRUCTURED_MODEL."""
        if requested is not None and not requested.startswith(_JEV_MODEL_PREFIX):
            return requested
        model = self.model or os.environ.get(MODEL_ENV, "").strip()
        if not model:
            raise ValueError(
                f"jev2structured: no model configured; pass model=... or set {MODEL_ENV}"
            )
        return model

    def openai_kwargs(self) -> dict[str, Any]:
        # A local server usually needs no key, but the OpenAI SDK insists on one.
        api_key = self.api_key
        if api_key is None and self.base_url is not None and not os.environ.get("OPENAI_API_KEY"):
            api_key = "unused"
        return {"base_url": self.base_url, "api_key": api_key}

    def plan(self, state: Any, questions: Mapping[str, Question]) -> Plan:
        return plan_request(
            state,
            questions,
            reasoning=self.reasoning,
            system_prompt=self.system_prompt,
            mode=self.answers,
        )

    def request(self, plan: Plan, model: str) -> dict[str, Any]:
        # reasoning_effort="none" is the OpenAI-compatible off switch (OpenAI
        # reasoning models, Ollama); explicit completion_kwargs win.
        effort = {"reasoning_effort": "none"} if self.thinking is False else {}
        sampling = {} if self.temperature is None else {"temperature": self.temperature}
        return {
            **effort,
            **sampling,
            **self.completion_kwargs,
            "model": model,
            "messages": plan.messages,
            "response_format": plan.response_format,
        }


def _with_defaults(options: Mapping[str, Any]) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "model": None,
        "base_url": None,
        "api_key": None,
        "reasoning": False,
        "thinking": None,
        "answers": "labels",
        "temperature": 0.0,
        "system_prompt": None,
        "completion_kwargs": None,
    }
    unknown = set(options) - set(defaults)
    if unknown:
        raise TypeError(f"jev2structured: unknown options {sorted(unknown)}")
    return {**defaults, **options}


def _decode(plan: Plan, completion: Any, model: str) -> SystemOneResponse:
    usage = completion.usage
    return decode_answers(
        plan,
        completion.choices[0].message.content,
        model=completion.model or model,
        input_tokens=usage.prompt_tokens if usage is not None else None,
        output_tokens=usage.completion_tokens if usage is not None else None,
    )


class StructuredClient(TypeSafeClient):
    """A ``TypeSafeClient`` that answers System One questions via structured outputs.

    Args:
        model: Default model name; falls back to ``$JEV2STRUCTURED_MODEL``. A
            ``model=`` passed by jev overrides it, except Jev model names
            (``jev-*``), which are ignored.
        base_url: Endpoint root such as ``http://localhost:11434/v1``; defaults to
            the OpenAI SDK's ``$OPENAI_BASE_URL`` handling.
        api_key: Defaults to ``$OPENAI_API_KEY``; a placeholder is used for a
            custom ``base_url`` without one.
        openai_client: A preconfigured ``openai.OpenAI`` (or compatible) client;
            overrides ``base_url`` and ``api_key``.
        reasoning: Add a free-text reasoning property generated before the answers.
        thinking: ``False`` sends ``reasoning_effort="none"`` to turn a thinking
            model's thinking off; ``None`` (default) leaves the endpoint default.
            Models that reject ``reasoning_effort`` (e.g. gpt-4.1) need ``None``.
        answers: ``"labels"`` (default) asks for one value per question and
            returns certain answers; ``"probabilities"`` asks for a probability
            per option and returns System One distributions (slower, more output).
        temperature: Sampling temperature, default 0: a decision should not be a
            dice roll, and on jevbench qwen3.8:27b lost 4.7 points of accuracy to
            Ollama's default sampling. ``None`` sends nothing, for models that
            reject the parameter (OpenAI reasoning models).
        system_prompt: Replace the default system prompt.
        completion_kwargs: Extra ``chat.completions.create`` arguments
            (``seed``, ``max_tokens``, ``extra_body``, ...); they override the above.

    The OpenAI client is created on first use, so constructing this is free and
    needs no environment.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        openai_client: OpenAI | None = None,
        reasoning: bool = False,
        thinking: bool | None = None,
        answers: AnswerMode = "labels",
        temperature: float | None = 0.0,
        system_prompt: str | None = None,
        completion_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        # TypeSafeClient.__init__ is deliberately not called: it requires a
        # TypeSafe API key and opens an HTTP pool this client never uses.
        self._settings = _Settings(
            model=model,
            base_url=base_url,
            api_key=api_key,
            reasoning=reasoning,
            thinking=thinking,
            answers=answers,
            temperature=temperature,
            system_prompt=system_prompt,
            completion_kwargs=completion_kwargs,
        )
        self._openai = openai_client

    def reconfigure(self, **options: Any) -> None:
        """Replace this client's settings (same keywords as the constructor, minus ``openai_client``)."""
        self._settings = _Settings(**_with_defaults(options))
        self._openai = None

    @property
    def openai(self) -> OpenAI:
        """The underlying OpenAI client, created on first access."""
        if self._openai is None:
            self._openai = OpenAI(**self._settings.openai_kwargs())
        return self._openai

    def system_one(  # type: ignore[override]  # narrower than the SDK overloads by design
        self,
        state: Any,
        questions: Mapping[str, Question],
        *,
        model: str | None = None,
        **_: Any,
    ) -> SystemOneResponse:
        """Answer named questions about ``state`` with one structured-output call."""
        resolved = self._settings.resolve_model(model)
        plan = self._settings.plan(state, questions)
        completion = self.openai.chat.completions.create(**self._settings.request(plan, resolved))
        return _decode(plan, completion, resolved)

    def close(self) -> None:
        if self._openai is not None:
            self._openai.close()


class AsyncStructuredClient(AsyncTypeSafeClient):
    """The async form of ``StructuredClient``; same arguments.

    Without an explicit ``openai_client``, one ``AsyncOpenAI`` is created per
    event loop (httpx pools are loop-bound), so a single instance is safe to
    share across ``asyncio.run`` calls.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        openai_client: AsyncOpenAI | None = None,
        reasoning: bool = False,
        thinking: bool | None = None,
        answers: AnswerMode = "labels",
        temperature: float | None = 0.0,
        system_prompt: str | None = None,
        completion_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        self._settings = _Settings(
            model=model,
            base_url=base_url,
            api_key=api_key,
            reasoning=reasoning,
            thinking=thinking,
            answers=answers,
            temperature=temperature,
            system_prompt=system_prompt,
            completion_kwargs=completion_kwargs,
        )
        self._openai = openai_client
        self._per_loop: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, AsyncOpenAI] = (
            weakref.WeakKeyDictionary()
        )

    def reconfigure(self, **options: Any) -> None:
        """Replace this client's settings (same keywords as the constructor, minus ``openai_client``).

        Per-loop clients are dropped, not closed: closing needs their loop.
        """
        self._settings = _Settings(**_with_defaults(options))
        self._openai = None
        self._per_loop = weakref.WeakKeyDictionary()

    @property
    def openai(self) -> AsyncOpenAI:
        """The ``AsyncOpenAI`` client for the running event loop."""
        if self._openai is not None:
            return self._openai
        loop = asyncio.get_running_loop()
        client = self._per_loop.get(loop)
        if client is None:
            client = AsyncOpenAI(**self._settings.openai_kwargs())
            self._per_loop[loop] = client
        return client

    async def system_one(  # type: ignore[override]  # narrower than the SDK overloads by design
        self,
        state: Any,
        questions: Mapping[str, Question],
        *,
        model: str | None = None,
        **_: Any,
    ) -> SystemOneResponse:
        """Answer named questions about ``state`` with one structured-output call."""
        resolved = self._settings.resolve_model(model)
        plan = self._settings.plan(state, questions)
        completion = await self.openai.chat.completions.create(**self._settings.request(plan, resolved))
        return _decode(plan, completion, resolved)

    async def close(self) -> None:
        if self._openai is not None:
            await self._openai.close()
        for client in list(self._per_loop.values()):
            await client.close()
