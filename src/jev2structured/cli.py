"""``jev2structured`` command line: ``serve`` a stable HTTP endpoint, or ``run`` once.

Endpoint settings are options with environment fallbacks, and a ``.env`` in the
working directory is loaded first, so a typical invocation needs no flags::

    jev2structured serve examples.triage:triage examples.triage:Triage
    echo "I was charged twice" | jev2structured run examples.triage:Triage
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from dotenv import load_dotenv

import jev2structured as j2s
from jev2structured._client import MODEL_ENV
from jev2structured._schema import AnswerMode

app = typer.Typer(
    name="jev2structured",
    help="Jev-style typed decisions answered by an OpenAI-compatible structured-output endpoint.",
    no_args_is_help=True,
    add_completion=False,
)

_ENDPOINT = "Endpoint"

ModelOpt = Annotated[
    str | None, typer.Option("--model", "-m", envvar=MODEL_ENV, help="Model name.", rich_help_panel=_ENDPOINT)
]
BaseUrlOpt = Annotated[
    str | None,
    typer.Option(envvar="OPENAI_BASE_URL", help="OpenAI-compatible API root, e.g. http://host:11434/v1.", rich_help_panel=_ENDPOINT),
]
ApiKeyOpt = Annotated[
    str | None,
    typer.Option(envvar="OPENAI_API_KEY", help="API key (optional for local servers).", show_default=False, rich_help_panel=_ENDPOINT),
]
ThinkingOpt = Annotated[
    bool | None,
    typer.Option(
        "--thinking/--no-thinking",
        envvar="JEV2STRUCTURED_THINKING",
        help="--no-thinking sends reasoning_effort=none. Unset: endpoint default.",
        show_default=False,
        rich_help_panel=_ENDPOINT,
    ),
]
ReasoningOpt = Annotated[
    bool,
    typer.Option(
        "--reasoning",
        envvar="JEV2STRUCTURED_REASONING",
        help="Add a free-text reasoning field before the answers.",
        rich_help_panel=_ENDPOINT,
    ),
]
AnswersOpt = Annotated[
    str,
    typer.Option(
        envvar="JEV2STRUCTURED_ANSWERS",
        help="'labels': one value per question. 'probabilities': a probability per option "
        "(real System One distributions; slower).",
        rich_help_panel=_ENDPOINT,
    ),
]
TemperatureOpt = Annotated[
    str,
    typer.Option(
        envvar="JEV2STRUCTURED_TEMPERATURE",
        help="Sampling temperature, or 'none' to send none (OpenAI reasoning models reject it).",
        rich_help_panel=_ENDPOINT,
    ),
]
AppDirOpt = Annotated[
    Path, typer.Option(help="Directory added to sys.path before importing targets.", show_default=".")
]


def _parse_temperature(raw: str) -> float | None:
    if raw.strip().lower() in ("none", ""):
        return None
    try:
        return float(raw)
    except ValueError:
        raise _fail(f"--temperature must be a number or 'none', got {raw!r}") from None


def _configure(
    model: str | None,
    base_url: str | None,
    api_key: str | None,
    thinking: bool | None,
    reasoning: bool,
    answers: str,
    temperature: str,
) -> None:
    if answers not in ("labels", "probabilities"):
        raise _fail(f"--answers must be 'labels' or 'probabilities', got {answers!r}")
    mode: AnswerMode = "probabilities" if answers == "probabilities" else "labels"
    j2s.configure(
        model=model,
        base_url=base_url,
        api_key=api_key,
        thinking=thinking,
        reasoning=reasoning,
        answers=mode,
        temperature=_parse_temperature(temperature),
    )


def _fail(message: str) -> typer.Exit:
    typer.secho(f"error: {message}", fg=typer.colors.RED, err=True)
    return typer.Exit(code=1)


@app.command()
def serve(
    targets: Annotated[
        list[str] | None,
        typer.Argument(
            metavar="TARGET...",
            help="Targets to expose as typed routes: \\[name=]package.module:attr "
            "(a pydantic model class or an @fn function).",
            show_default=False,
        ),
    ] = None,
    host: Annotated[str, typer.Option(envvar="JEV2STRUCTURED_HOST", help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(envvar="JEV2STRUCTURED_PORT", help="Bind port.")] = 8000,
    token: Annotated[
        str | None,
        typer.Option(
            envvar="JEV2STRUCTURED_TOKEN",
            help="Require 'Authorization: Bearer <token>' on API routes.",
            show_default=False,
        ),
    ] = None,
    app_dir: AppDirOpt = Path("."),
    model: ModelOpt = None,
    base_url: BaseUrlOpt = None,
    api_key: ApiKeyOpt = None,
    thinking: ThinkingOpt = None,
    reasoning: ReasoningOpt = False,
    answers: AnswersOpt = "labels",
    temperature: TemperatureOpt = "0",
) -> None:
    """Serve a TypeSafe-compatible /v1/systemone API plus a typed route per target."""
    import uvicorn

    from jev2structured._targets import load_targets
    from jev2structured.server import create_app

    _configure(model, base_url, api_key, thinking, reasoning, answers, temperature)
    try:
        loaded = load_targets(targets or [], app_dir)
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    for target in loaded.values():
        prefix = "/decide" if target.kind == "model" else "/fn"
        typer.echo(f"route {prefix}/{target.name} -> {target.spec}", err=True)
    uvicorn.run(create_app(loaded, token=token), host=host, port=port)


def _read_payload(source: str, *, batch: bool) -> Any:
    """JSON if it parses, else raw text. With ``batch``: a JSON array or JSON Lines."""
    text = sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        if not batch:
            return text.strip()
    try:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    except json.JSONDecodeError as exc:
        raise ValueError(f"--map input must be a JSON array or JSON Lines: {exc}") from exc


@app.command()
def run(
    target: Annotated[
        str,
        typer.Argument(
            metavar="TARGET", help="\\[name=]package.module:attr: a pydantic model class or an @fn function."
        ),
    ],
    source: Annotated[
        str,
        typer.Argument(
            metavar="INPUT",
            help="File to read, or '-' for stdin. Model targets take the state (JSON or plain text); "
            "@fn targets take a JSON object of arguments (or the bare value when there is one required argument).",
        ),
    ] = "-",
    batch: Annotated[
        bool,
        typer.Option("--map", help="INPUT is a JSON array or JSON Lines; answer all items in one request."),
    ] = False,
    indent: Annotated[int | None, typer.Option(help="JSON indent; 0 prints one line.")] = 2,
    app_dir: AppDirOpt = Path("."),
    model: ModelOpt = None,
    base_url: BaseUrlOpt = None,
    api_key: ApiKeyOpt = None,
    thinking: ThinkingOpt = None,
    reasoning: ReasoningOpt = False,
    answers: AnswersOpt = "labels",
    temperature: TemperatureOpt = "0",
) -> None:
    """Answer one input (or one batch with --map) and print the result as JSON."""
    from jev2structured._targets import load_targets

    _configure(model, base_url, api_key, thinking, reasoning, answers, temperature)
    try:
        loaded = next(iter(load_targets([target], app_dir).values()))
        payload = _read_payload(source, batch=batch)
        if batch:
            if not isinstance(payload, list):
                raise ValueError("--map input must be a JSON array or JSON Lines")
            items: list[Any] = payload  # pyright: ignore[reportUnknownVariableType]
            results = asyncio.run(loaded.map(items))
            output: Any = [r.model_dump(mode="json") for r in results]
        else:
            output = asyncio.run(loaded.call(loaded.coerce_input(payload))).model_dump(mode="json")
    except (ImportError, AttributeError, TypeError, ValueError, OSError) as exc:
        raise _fail(str(exc)) from exc
    except Exception as exc:  # upstream/API errors: report, don't dump a traceback
        raise _fail(f"{type(exc).__name__}: {exc}") from exc
    typer.echo(json.dumps(output, ensure_ascii=False, indent=indent or None))


def main() -> None:
    load_dotenv(Path.cwd() / ".env", override=False)
    app()


if __name__ == "__main__":
    main()
