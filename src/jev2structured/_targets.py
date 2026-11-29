"""Load user-defined decisions (``module:attr``) as uniform async targets.

A target is either:

- a pydantic model class (plain or ``jev2structured.BaseModel``): the input is
  a state, answered with ``adecide``;
- a ``@jev2structured.fn`` function: the input is the function's arguments.

Both kinds support ``map`` (one batched request over many inputs). The CLI's
``run`` and the server's typed routes share this module.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import re
import sys
import typing
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, create_model

import jev2structured as j2s

__all__ = ["StateInput", "Target", "load_target", "load_targets"]

JSONState = str | dict[str, Any] | list[Any]


class StateInput(BaseModel):
    """Request body for a model target: the state to decide about."""

    state: JSONState


@dataclass(frozen=True)
class Target:
    """A loaded decision: validated input model in, result model out."""

    name: str
    spec: str
    kind: Literal["model", "fn"]
    result: type[BaseModel]
    # Request body for a single call: StateInput, or the function's arguments.
    input: type[BaseModel]
    doc: str | None
    _call: Callable[[BaseModel], Awaitable[BaseModel]]
    _map: Callable[[Sequence[Any]], Awaitable[list[BaseModel]]]

    async def call(self, payload: BaseModel) -> BaseModel:
        return await self._call(payload)

    async def map(self, items: Sequence[Any]) -> list[BaseModel]:
        return await self._map(items)

    def coerce_input(self, raw: Any) -> BaseModel:
        """Validate a CLI payload: a state for models, an argument object for functions.

        A function with exactly one required argument also accepts that
        argument's value directly when the payload is not an object of
        argument names.
        """
        if self.kind == "model":
            return self.input.model_validate({"state": raw})
        fields = self.input.model_fields
        if isinstance(raw, dict) and set(raw) <= set(fields) and (raw or not fields):
            return self.input.model_validate(raw)
        required = [name for name, field in fields.items() if field.is_required()]
        if len(required) == 1:
            return self.input.model_validate({required[0]: raw})
        raise ValueError(
            f"{self.spec} takes arguments {list(fields)}; pass a JSON object with those keys"
        )


def _resolve(spec: str) -> Any:
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"target {spec!r} must look like 'package.module:attribute'")
    obj: Any = importlib.import_module(module_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def _is_model_class(obj: Any) -> bool:
    return isinstance(obj, type) and issubclass(obj, BaseModel)


def _is_jev_fn(obj: Any) -> bool:
    return callable(obj) and hasattr(obj, "map") and hasattr(obj, "state")


def _model_target(name: str, spec: str, cls: type[BaseModel]) -> Target:
    async def call(payload: BaseModel) -> BaseModel:
        assert isinstance(payload, StateInput)
        return await j2s.adecide(payload.state, cls)

    async def map_(items: Sequence[Any]) -> list[BaseModel]:
        decider: Any = j2s._decider(  # pyright: ignore[reportPrivateUsage]
            cls, is_async=True, model=None, client=None, bool_threshold=None
        )
        return await decider.map(list(items))

    return Target(name, spec, "model", cls, StateInput, inspect.getdoc(cls), call, map_)


def _fn_target(name: str, spec: str, func: Any) -> Target:
    hints = typing.get_type_hints(func)
    result = hints.get("return")
    if not _is_model_class(result):
        raise TypeError(f"target {spec!r} must return a pydantic model, got {result!r}")
    assert isinstance(result, type)

    fields: dict[str, Any] = {}
    for param in inspect.signature(func).parameters.values():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            raise TypeError(f"target {spec!r}: *args/**kwargs are not supported")
        annotation = hints.get(param.name, Any)
        default = ... if param.default is param.empty else param.default
        fields[param.name] = (annotation, default)
    model_name = "".join(p.title() for p in re.split(r"[^A-Za-z0-9]+", name)) + "Input"
    input_model: type[BaseModel] = create_model(model_name, **fields)

    is_async = inspect.iscoroutinefunction(func)

    async def call(payload: BaseModel) -> BaseModel:
        # Attribute access, not model_dump: nested models stay models.
        kwargs = {key: getattr(payload, key) for key in type(payload).model_fields}
        if is_async:
            return await func(**kwargs)
        return await asyncio.to_thread(func, **kwargs)

    async def map_(items: Sequence[Any]) -> list[BaseModel]:
        if is_async:
            return await func.map(list(items))
        return await asyncio.to_thread(func.map, list(items))

    doc = inspect.getdoc(func)
    return Target(name, spec, "fn", result, input_model, doc, call, map_)


def load_target(spec: str) -> Target:
    """Load ``[name=]package.module:attr``; the name defaults to the attribute's."""
    name, sep, path = spec.partition("=")
    if not sep:
        name, path = "", spec
    obj = _resolve(path)
    name = name or path.rpartition(":")[2].rpartition(".")[2]
    if _is_model_class(obj):
        return _model_target(name, path, obj)
    if _is_jev_fn(obj):
        return _fn_target(name, path, obj)
    raise TypeError(
        f"target {path!r} is neither a pydantic model class nor a @jev2structured.fn function"
    )


def load_targets(specs: Iterable[str], app_dir: Path | None = None) -> dict[str, Target]:
    """Load targets by spec, rejecting duplicate names. ``app_dir`` joins ``sys.path``."""
    directory = str((app_dir or Path.cwd()).resolve())
    if directory not in sys.path:
        sys.path.insert(0, directory)
    targets: dict[str, Target] = {}
    for spec in specs:
        target = load_target(spec)
        if target.name in targets:
            raise ValueError(
                f"duplicate target name {target.name!r}; rename one with 'name=module:attr'"
            )
        targets[target.name] = target
    return targets
