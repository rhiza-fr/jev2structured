"""Adapter tests against a fake chat-completions client (no network)."""

from __future__ import annotations

import asyncio
import json
from enum import Enum
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from pydantic import BaseModel, Field

import jev2structured as j2s
from jev2structured import (
    AsyncStructuredClient,
    StructuredClient,
    StructuredOutputError,
)
from jev2structured._schema import plan_request


class Dept(Enum):
    BILLING = "billing"
    TECH = "technical"


class Triage(BaseModel):
    department: Literal["billing", "technical", "sales"]
    is_urgent: bool = Field(description="Does this need a reply today?")
    frustration: int = Field(ge=0, le=2)
    heat: float = Field(ge=0.0, le=1.0, json_schema_extra={"levels": ["cold", "warm", "hot"]})
    team: Dept


ANSWER = {
    "department": "billing",
    "is_urgent": True,
    "frustration": "2",
    "heat": "warm",
    "team": "billing",
}


def _completion(content: str) -> Any:
    return SimpleNamespace(
        model="fake-model",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
    )


class FakeOpenAI:
    """Records requests; replies with ``reply(request) -> dict``."""

    def __init__(self, reply: Any) -> None:
        self.requests: list[dict[str, Any]] = []
        self._reply = reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request: Any) -> Any:
        self.requests.append(request)
        reply = self._reply(request)
        return _completion(reply if isinstance(reply, str) else json.dumps(reply))

    def close(self) -> None:
        pass


class FakeAsyncOpenAI(FakeOpenAI):
    def __init__(self, reply: Any) -> None:
        super().__init__(reply)
        sync_create = self._create

        async def acreate(**request: Any) -> Any:
            return sync_create(**request)

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=acreate))


def _schema(request: dict[str, Any]) -> dict[str, Any]:
    return request["response_format"]["json_schema"]["schema"]


def test_schema_maps_each_question_type() -> None:
    fake = FakeOpenAI(lambda _: ANSWER)
    client = StructuredClient(model="m", openai_client=fake)  # type: ignore[arg-type]

    @j2s.fn(client=client)
    def triage(ticket: str) -> Triage:
        """Ticket: {{ ticket }}"""
        return triage.state()

    triage("charged twice")
    request = fake.requests[0]
    schema = _schema(request)
    props = schema["properties"]
    assert request["model"] == "m"
    assert request["response_format"]["json_schema"]["strict"] is True
    assert schema["additionalProperties"] is False
    assert schema["required"] == list(props)
    assert props["department"]["enum"] == ["billing", "technical", "sales"]
    assert props["is_urgent"]["type"] == "boolean"
    assert "reply today" in props["is_urgent"]["description"]
    assert props["frustration"]["enum"] == ["0", "1", "2"]
    assert props["heat"]["enum"] == ["cold", "warm", "hot"]
    assert props["team"]["enum"] == ["billing", "technical"]
    assert "Ticket: charged twice" in request["messages"][1]["content"]


def test_fn_returns_typed_model() -> None:
    client = StructuredClient(model="m", openai_client=FakeOpenAI(lambda _: ANSWER))  # type: ignore[arg-type]

    @j2s.fn(client=client)
    def triage(ticket: str) -> Triage:
        """{{ ticket }}"""
        return triage.state()

    result = triage("x")
    assert result == Triage(department="billing", is_urgent=True, frustration=2, heat=0.5, team=Dept.BILLING)


def test_async_fn() -> None:
    client = AsyncStructuredClient(model="m", openai_client=FakeAsyncOpenAI(lambda _: ANSWER))  # type: ignore[arg-type]

    @j2s.fn(client=client)
    async def triage(ticket: str) -> Triage:
        """{{ ticket }}"""
        return triage.state()

    assert asyncio.run(triage("x")).team is Dept.BILLING


def test_map_batches_into_one_call() -> None:
    fake = FakeOpenAI(lambda r: {k: ANSWER[k.split("_", 1)[1]] for k in _schema(r)["properties"]})
    client = StructuredClient(model="m", openai_client=fake)  # type: ignore[arg-type]

    @j2s.fn(client=client)
    def triage(ticket: str) -> Triage:
        """{{ ticket }}"""
        if ticket == "skip":
            return Triage(department="sales", is_urgent=False, frustration=0, heat=0.0, team=Dept.TECH)
        return triage.state()

    results = triage.map(["a", "skip", "c"])
    assert len(fake.requests) == 1
    assert sorted(_schema(fake.requests[0])["properties"])[:2] == ["0_department", "0_frustration"]
    assert [r.department for r in results] == ["billing", "sales", "billing"]


def test_decide_and_class_form() -> None:
    class Spam(j2s.BaseModel):
        __jev_model__ = "class-model"
        is_spam: bool

    fake = FakeOpenAI(lambda _: {"is_spam": True})
    j2s._default_sync._openai = fake  # type: ignore[assignment]
    try:
        assert Spam.decide("BUY NOW").is_spam is True
        assert fake.requests[-1]["model"] == "class-model"
        assert j2s.decide("hello", Spam, model="other").is_spam is True
        assert fake.requests[-1]["model"] == "other"
    finally:
        j2s._default_sync._openai = None


def test_reasoning_property_comes_first() -> None:
    plan = plan_request("s", {"ok": {"type": "noul", "instructions": "ok?"}}, reasoning=True)
    assert list(plan.response_format["json_schema"]["schema"]["properties"]) == ["_reasoning", "ok"]


def test_colliding_score_levels_use_indices() -> None:
    plan = plan_request("s", {"q": {"type": "score", "criteria": ["same", "same"]}})
    prop = plan.response_format["json_schema"]["schema"]["properties"]["q"]
    assert prop == {**prop, "type": "integer", "enum": [0, 1]}


def test_jev_model_names_fall_back_to_default() -> None:
    fake = FakeOpenAI(lambda _: {"ok": False})
    client = StructuredClient(model="real", openai_client=fake)  # type: ignore[arg-type]
    client.system_one("s", {"ok": {"type": "noul"}}, model="jev-latest")
    assert fake.requests[0]["model"] == "real"


@pytest.mark.parametrize(
    "content",
    ["", "not json", "[]", json.dumps({**ANSWER, "department": "hr"}), json.dumps({"department": "billing"})],
)
def test_invalid_output_raises(content: str) -> None:
    client = StructuredClient(model="m", openai_client=FakeOpenAI(lambda _: content))  # type: ignore[arg-type]

    @j2s.fn(client=client)
    def triage(ticket: str) -> Triage:
        """{{ ticket }}"""
        return triage.state()

    with pytest.raises(StructuredOutputError):
        triage("x")


def test_missing_model_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(j2s.MODEL_ENV, raising=False)
    client = StructuredClient(openai_client=FakeOpenAI(lambda _: {}))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=j2s.MODEL_ENV):
        client.system_one("s", {"ok": {"type": "noul"}})


@pytest.mark.parametrize(
    ("thinking", "extra", "expected"),
    [(None, {}, None), (True, {}, None), (False, {}, "none"), (False, {"reasoning_effort": "low"}, "low")],
)
def test_thinking_switch(thinking: bool | None, extra: dict[str, Any], expected: str | None) -> None:
    fake = FakeOpenAI(lambda _: {"ok": True})
    client = StructuredClient(model="m", openai_client=fake, thinking=thinking, completion_kwargs=extra)  # type: ignore[arg-type]
    client.system_one("s", {"ok": {"type": "noul"}})
    assert fake.requests[0].get("reasoning_effort") == expected


PROB_ANSWER = {
    "department": {"billing": 0.7, "technical": 0.2, "sales": 0.1},
    "is_urgent": {"yes": 0.8, "no": 0.2},
    "frustration": {"0": 0.1, "1": 0.3, "2": 0.6},
    "heat": {"0": 0.0, "1": 0.5, "2": 0.5},
    "team": {"billing": 0.9, "technical": 0.1},
}


def test_probabilities_schema_asks_for_a_distribution_per_question() -> None:
    plan = plan_request(
        "s",
        {
            "ok": {"type": "noul"},
            "c": {"type": "choice", "criteria": {"a": None, "b": "B"}},
            "s": {"type": "score", "criteria": ["low", "high"]},
        },
        mode="probabilities",
    )
    props = plan.response_format["json_schema"]["schema"]["properties"]
    assert props["ok"]["required"] == ["yes", "no"]
    assert props["c"]["required"] == ["a", "b"]
    assert props["s"]["required"] == ["0", "1"]
    assert all(p["additionalProperties"] is False for p in props.values())
    assert "probability" in plan.messages[0]["content"]


def test_probabilities_mode_returns_system_one_distributions() -> None:
    fake = FakeOpenAI(lambda _: PROB_ANSWER)
    client = StructuredClient(model="m", openai_client=fake, answers="probabilities")  # type: ignore[arg-type]
    plan_questions = {
        "is_urgent": {"type": "noul"},
        "department": {"type": "choice", "criteria": {"billing": None, "technical": None, "sales": None}},
        "frustration": {"type": "score", "criteria": ["0", "1", "2"]},
    }
    response = client.system_one("s", plan_questions)
    assert response.nouls["is_urgent"].noul == pytest.approx(0.8)
    choice = response.choices["department"]
    assert (choice.choice, choice.confidence) == ("billing", pytest.approx(0.7))
    assert choice.probabilities["sales"] == pytest.approx(0.1)
    score = response.scores["frustration"]
    assert score.score == pytest.approx(1.5)  # 0*0.1 + 1*0.3 + 2*0.6
    assert score.probabilities[2] == pytest.approx(0.6)


def test_probabilities_flow_through_jev_coercion() -> None:
    client = StructuredClient(model="m", openai_client=FakeOpenAI(lambda _: PROB_ANSWER), answers="probabilities")  # type: ignore[arg-type]

    @j2s.fn(client=client, bool_threshold=0.9)
    def triage(ticket: str) -> Triage:
        """{{ ticket }}"""
        return triage.state()

    result = triage("x")
    assert result.is_urgent is False  # p(yes)=0.8 < threshold 0.9: the threshold now matters
    assert result.frustration == 2  # round(1.5) under jev's int rule
    assert result.heat == pytest.approx(0.75)  # expected level 1.5 of 0..2, interpolated
    assert result.department == "billing" and result.team is Dept.BILLING


def test_rounding_is_rescaled() -> None:
    fake = FakeOpenAI(lambda _: {"c": {"a": 0.333, "b": 0.333, "c": 0.333}})
    client = StructuredClient(model="m", openai_client=fake, answers="probabilities")  # type: ignore[arg-type]
    choice = client.system_one("s", {"c": {"type": "choice", "criteria": {"a": None, "b": None, "c": None}}}).choices["c"]
    assert sum(choice.probabilities.values()) == pytest.approx(1.0)
    assert choice.choice == "a"  # first maximum wins ties


@pytest.mark.parametrize(
    "value",
    [
        {"yes": 0.5, "no": 0.3},  # sums to 0.8
        {"yes": 1.2, "no": -0.2},  # out of range
        {"yes": 0.0, "no": 0.0},  # no mass
        {"yes": True, "no": False},  # booleans are not numbers here
        {"yes": 1.0},  # missing option
        True,  # labels-mode answer in probabilities mode
    ],
)
def test_bad_distributions_are_rejected(value: Any) -> None:
    client = StructuredClient(model="m", openai_client=FakeOpenAI(lambda _: {"ok": value}), answers="probabilities")  # type: ignore[arg-type]
    with pytest.raises(StructuredOutputError):
        client.system_one("s", {"ok": {"type": "noul"}})


@pytest.mark.parametrize(("temperature", "expected"), [(0.0, 0.0), (0.7, 0.7), (None, "absent")])
def test_temperature_defaults_to_zero_and_can_be_omitted(temperature: float | None, expected: Any) -> None:
    fake = FakeOpenAI(lambda _: {"ok": True})
    client = StructuredClient(model="m", openai_client=fake, temperature=temperature)  # type: ignore[arg-type]
    client.system_one("s", {"ok": {"type": "noul"}})
    assert fake.requests[0].get("temperature", "absent") == expected
    fake2 = FakeOpenAI(lambda _: {"ok": True})
    StructuredClient(model="m", openai_client=fake2).system_one("s", {"ok": {"type": "noul"}})  # type: ignore[arg-type]
    assert fake2.requests[0]["temperature"] == 0.0
