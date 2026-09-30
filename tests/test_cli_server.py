"""CLI and server tests, with the OpenAI SDK replaced by a fake (no network)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner
from typesafe_sdk import SystemOneResponse

import jev2structured as j2s
from jev2structured import _client
from jev2structured._targets import load_targets
from jev2structured.cli import app as cli_app
from jev2structured.server import create_app

from test_adapter import FakeAsyncOpenAI, FakeOpenAI

ROOT = Path(__file__).resolve().parents[1]
ANSWER = {"department": "billing", "is_urgent": True, "frustration": "2", "heat": "hot", "team": "payments"}


def _answer(request: dict[str, Any]) -> dict[str, Any]:
    """Answer every schema property, including batched "0_field" keys."""
    out: dict[str, Any] = {}
    for key in request["response_format"]["json_schema"]["schema"]["properties"]:
        field = key.split("_", 1)[1] if key[0].isdigit() else key
        out[key] = ANSWER.get(field, True)
    return out


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeAsyncOpenAI:
    """Every client the package creates talks to one fake."""
    fake_async = FakeAsyncOpenAI(_answer)
    fake_sync = FakeOpenAI(_answer)
    fake_sync.requests = fake_async.requests
    monkeypatch.setattr(_client, "AsyncOpenAI", lambda **_: fake_async)
    monkeypatch.setattr(_client, "OpenAI", lambda **_: fake_sync)
    j2s.configure(model="test-model")
    yield fake_async
    j2s.configure()


@pytest.fixture
def http(fake: FakeAsyncOpenAI) -> TestClient:
    targets = load_targets(
        ["examples.triage:triage", "examples.triage:Triage", "examples.triage:Spam"], ROOT
    )
    return TestClient(create_app(targets))


def test_systemone_is_typesafe_compatible(http: TestClient) -> None:
    body = {
        "state": "I was charged twice",
        "model": "jev-latest",
        "questions": {
            "is_urgent": {"type": "noul", "instructions": "Urgent?"},
            "department": {"type": "choice", "criteria": {"billing": None, "sales": "Buying"}},
            "frustration": {"type": "score", "criteria": ["0", "1", "2"]},
        },
    }
    response = http.post("/v1/systemone", json=body)
    assert response.status_code == 200, response.text
    assert response.headers["x-typesafe-request-id"]
    # The SDK's own response model accepts the body.
    parsed = SystemOneResponse.model_validate_json(response.content)
    assert parsed.model == "fake-model"
    assert parsed.choices["department"].choice == "billing"
    assert parsed.nouls["is_urgent"].noul == 1.0


def test_systemone_rejects_bad_questions(http: TestClient) -> None:
    for questions in ({}, {"q": {"type": "bogus"}}, {"q": {"type": "choice"}}):
        assert http.post("/v1/systemone", json={"state": "x", "questions": questions}).status_code == 422


def test_model_route(http: TestClient, fake: FakeAsyncOpenAI) -> None:
    response = http.post("/decide/Triage", json={"state": "charged twice"})
    assert response.status_code == 200, response.text
    assert response.json() == {"department": "billing", "is_urgent": True, "frustration": 2, "heat": 1.0, "team": "payments"}
    assert fake.requests[-1]["model"] == "test-model"


def test_fn_route_validates_arguments(http: TestClient, fake: FakeAsyncOpenAI) -> None:
    ok = http.post("/fn/triage", json={"ticket": "charged twice", "customer_tier": "enterprise"})
    assert ok.status_code == 200, ok.text
    assert "enterprise customer" in fake.requests[-1]["messages"][1]["content"]
    assert http.post("/fn/triage", json={"ticket": "x", "customer_tier": "gold"}).status_code == 422
    assert http.post("/fn/triage", json={}).status_code == 422


def test_map_routes_batch(http: TestClient, fake: FakeAsyncOpenAI) -> None:
    before = len(fake.requests)
    response = http.post("/fn/triage/map", json={"items": ["a", "b", "c"]})
    assert response.status_code == 200, response.text
    assert len(response.json()) == 3
    spam = http.post("/decide/Spam/map", json={"items": ["a", "b"]})
    assert spam.json() == [{"is_spam": True}, {"is_spam": True}]
    assert len(fake.requests) == before + 2


def test_openapi_publishes_typed_schemas(http: TestClient) -> None:
    schemas = http.get("/openapi.json").json()["components"]["schemas"]
    assert {"Triage", "TriageInput", "StateInput", "Spam"} <= set(schemas)
    assert schemas["TriageInput"]["required"] == ["ticket"]


def test_bad_model_output_is_502(http: TestClient, fake: FakeAsyncOpenAI) -> None:
    fake._reply = lambda _: {"is_spam": "maybe"}  # type: ignore[attr-defined]
    assert http.post("/decide/Spam", json={"state": "x"}).status_code == 502


def test_token_auth(fake: FakeAsyncOpenAI) -> None:
    client = TestClient(create_app({}, token="s3cret"))
    body = {"state": "x", "questions": {"q": {"type": "noul"}}}
    assert client.post("/v1/systemone", json=body).status_code == 401
    ok = client.post("/v1/systemone", json=body, headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200
    assert client.get("/health").status_code == 200


def _run(args: list[str], stdin: str) -> Any:
    result = CliRunner().invoke(
        cli_app, ["run", *args, "--app-dir", str(ROOT), "--model", "test-model", "--indent", "0"], input=stdin
    )
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def test_cli_run_model_with_plain_text(fake: FakeAsyncOpenAI) -> None:
    assert _run(["examples.triage:Spam"], "BUY NOW") == {"is_spam": True}
    assert "BUY NOW" in fake.requests[-1]["messages"][1]["content"]


def test_cli_run_fn_with_bare_value_or_object(fake: FakeAsyncOpenAI) -> None:
    assert _run(["examples.triage:triage"], "charged twice")["department"] == "billing"
    _run(["examples.triage:triage"], json.dumps({"ticket": "x", "customer_tier": "pro"}))
    assert "pro customer" in fake.requests[-1]["messages"][1]["content"]


def test_cli_run_map_jsonl(fake: FakeAsyncOpenAI) -> None:
    out = _run(["examples.triage:Spam", "--map"], '"a"\n"b"\n')
    assert out == [{"is_spam": True}, {"is_spam": True}]


def test_cli_errors_are_one_line(fake: FakeAsyncOpenAI) -> None:
    result = CliRunner().invoke(cli_app, ["run", "examples.nope:X", "--app-dir", str(ROOT)], input="x")
    assert result.exit_code == 1
    assert "error:" in result.output and "Traceback" not in result.output
