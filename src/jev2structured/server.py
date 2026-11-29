"""HTTP server: a TypeSafe System One compatible API plus typed routes per target.

Routes:

- ``POST /v1/systemone``: the TypeSafe wire format (``state``, ``questions``,
  ``model``), so ``typesafe_sdk`` and ``jev`` work unmodified with
  ``TYPESAFE_BASE_URL`` pointing here.
- ``GET /v1/models``: the configured model, in TypeSafe's list format.
- ``POST /decide/{name}`` and ``/decide/{name}/map``: model targets.
- ``POST /fn/{name}`` and ``/fn/{name}/map``: ``@fn`` targets.
- ``GET /health``.

Typed routes publish their request and response schemas at ``/docs``.
"""

from __future__ import annotations

import inspect
import os
import secrets
import uuid
from collections.abc import Mapping
from importlib.metadata import version
from typing import Annotated, Any

import openai
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, ValidationError
from typesafe_sdk import Choice, Noul, Score

import jev2structured as j2s
from jev2structured._client import MODEL_ENV
from jev2structured._targets import Target

__all__ = ["create_app"]


class SystemOneRequest(BaseModel):
    """TypeSafe ``POST /v1/systemone`` body."""

    state: str | dict[str, Any] | list[Any]
    questions: dict[str, Annotated[Noul | Choice | Score, Field(discriminator="type")]] = Field(min_length=1)
    model: str | None = None


class MapInput(BaseModel):
    """Body for ``/map`` routes: one item per call, answered in one request."""

    items: list[Any]


def _auth(token: str | None) -> Any:
    """A dependency requiring ``Authorization: Bearer <token>`` when a token is set."""
    bearer = HTTPBearer(auto_error=False)

    async def check(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> None:  # noqa: B008
        if token is None:
            return
        if credentials is None or not secrets.compare_digest(credentials.credentials, token):
            raise HTTPException(status_code=401, detail="invalid or missing bearer token")

    return Depends(check)


def _typed_endpoint(body: type[BaseModel], run: Any) -> Any:
    """An endpoint whose single body parameter has a runtime-chosen model type.

    FastAPI reads the signature, so it is set explicitly rather than annotated.
    """

    async def endpoint(body: Any) -> Any:
        return await run(body)

    setattr(  # noqa: B010
        endpoint,
        "__signature__",
        inspect.Signature(
            [inspect.Parameter("body", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=body)]
        ),
    )
    return endpoint


def _add_target_routes(app: FastAPI, target: Target, auth: Any) -> None:
    prefix = "/decide" if target.kind == "model" else "/fn"
    path = f"{prefix}/{target.name}"

    async def call(body: BaseModel) -> BaseModel:
        return await target.call(body)

    async def map_(body: MapInput) -> list[BaseModel]:
        return await target.map(body.items)

    app.add_api_route(
        path,
        _typed_endpoint(target.input, call),
        methods=["POST"],
        response_model=target.result,
        summary=f"{target.spec}",
        description=target.doc or "",
        dependencies=[auth],
        tags=["targets"],
    )
    app.add_api_route(
        f"{path}/map",
        _typed_endpoint(MapInput, map_),
        methods=["POST"],
        response_model=list[target.result],  # type: ignore[name-defined]  # ty: ignore[invalid-type-form]
        summary=f"{target.spec} (batched)",
        description="Each item is one input; all items are answered in one request.",
        dependencies=[auth],
        tags=["targets"],
    )


def create_app(targets: Mapping[str, Target] | None = None, *, token: str | None = None) -> FastAPI:
    """Build the app. Endpoint settings come from ``jev2structured.configure``."""
    app = FastAPI(
        title="jev2structured",
        version=version("jev2structured"),
        description="Jev-style typed decisions answered by an OpenAI-compatible endpoint.",
    )
    auth = _auth(token)

    @app.exception_handler(j2s.StructuredOutputError)
    async def bad_output(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": f"invalid model output: {exc}"})

    @app.exception_handler(openai.APIError)
    async def upstream(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": f"upstream endpoint error: {exc}"})

    @app.exception_handler(ValidationError)
    async def invalid(_: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422, content={"detail": exc.errors(include_url=False, include_context=False)}
        )

    # ValueError is jev rejecting an input, so its message is for the caller.
    # Anything else (TypeError included) is a server bug: plain 500, logged.
    @app.exception_handler(ValueError)
    async def bad_request(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.get("/health", tags=["meta"])
    async def health() -> dict[str, Any]:
        return {"status": "ok", "targets": sorted(targets or {})}

    @app.get("/v1/models", dependencies=[auth], tags=["typesafe"])
    async def models() -> dict[str, Any]:
        model = j2s._default_async._settings.model or os.environ.get(MODEL_ENV, "")  # pyright: ignore[reportPrivateUsage]
        listed = [{"name": model, "description": "Configured structured-output model.", "release_date": ""}]
        return {"models": listed if model else []}

    @app.post("/v1/systemone", dependencies=[auth], tags=["typesafe"])
    async def system_one(body: SystemOneRequest) -> JSONResponse:
        response = await j2s._default_async.system_one(  # pyright: ignore[reportPrivateUsage]
            body.state, body.questions, model=body.model
        )
        return JSONResponse(
            content=response.model_dump(mode="json"),
            headers={"x-typesafe-request-id": uuid.uuid4().hex},
        )

    for target in (targets or {}).values():
        _add_target_routes(app, target, auth)
    return app
