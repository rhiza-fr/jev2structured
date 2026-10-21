# jev2structured

[jev](https://pypi.org/project/jev/)'s typed decision API, answered by any OpenAI-compatible
endpoint with structured outputs (OpenAI, vLLM, llama.cpp server, Ollama, LM Studio, ...).

You write the same `@fn` functions, `BaseModel` classes and `decide` calls as with jev. The
questions jev compiles from your Pydantic return model become a strict JSON schema sent as
`response_format`. The reply is validated and turned back into your model, fully typed.

This is an independent project. It is not affiliated with or endorsed by TypeSafe, the authors
of jev and the Jev models, or JevBench.

## Install

Requires Python 3.14. Not on PyPI; install from GitHub:

```sh
uv add git+https://github.com/rhiza-fr/jev2structured
# or
pip install git+https://github.com/rhiza-fr/jev2structured
```

Pin a release with `@v0.1.0` on the URL. The `jev2structured` and `j2s` commands are installed
with the package.

Configure with environment variables or `configure(...)`:

```sh
JEV2STRUCTURED_MODEL=gpt-4.1-mini
OPENAI_API_KEY=...
OPENAI_BASE_URL=http://localhost:11434/v1   # optional, any OpenAI-compatible server
```

## Usage

```python
from typing import Literal
from pydantic import BaseModel, Field
import jev2structured as jev

jev.configure(base_url="http://localhost:11434/v1", model="qwen3:8b", thinking=False)

class Triage(BaseModel):
    department: Literal["billing", "technical", "sales"]
    is_urgent: bool = Field(description="Does the customer need a reply today?")
    frustration: int = Field(ge=0, le=2)

@jev.fn
def triage(ticket: str) -> Triage:
    """A customer support ticket:

    {{ ticket }}
    """
    return triage.state()

triage("I was charged twice. Fix this NOW.")   # Triage(...)
triage.map(["...", "..."])                      # list[Triage], one request

jev.decide("I was charged twice.", Triage)      # function form

class Spam(jev.BaseModel):                      # class form
    __jev_model__ = "gpt-4.1-mini"
    is_spam: bool

Spam.decide("BUY NOW")
```

All jev semantics carry over unchanged: docstring Jinja templates, `fn.state(value)` evaluated
bodies, `return Model(...)` short-circuits, async functions, `.map`, `bool_threshold`,
`builder` and `state_payload`. Field rules are also the same as jev's: `bool`, `Literal[...]`,
`Enum`, and `int`/`float` with `Field(ge=, le=)`.

To use jev directly, pass a client:

```python
import jev
from jev2structured import StructuredClient

@jev.fn(client=StructuredClient(model="gpt-4.1-mini"))
def triage(ticket: str) -> Triage: ...
```

## Command line

Two commands: `serve` runs a long-lived HTTP endpoint, and `run` answers once and exits. Both
take endpoint settings from options, environment variables, or a `.env` file in the working
directory, so a typical invocation needs no flags:

```sh
# .env
OPENAI_BASE_URL=http://localhost:11434/v1
JEV2STRUCTURED_MODEL=qwen3:4b
JEV2STRUCTURED_THINKING=false
```

A target is `[name=]package.module:attr`, pointing at either a pydantic model class (the input
is a state) or an `@jev2structured.fn` function (the input is its arguments). Modules are
imported relative to `--app-dir` (default: the working directory). See `examples/triage.py`, and `examples/README.md` for the library examples.

### serve

```sh
uv run jev2structured serve examples.triage:triage examples.triage:Triage --port 8000
```

| Route | Body | Returns |
|---|---|---|
| `POST /v1/systemone` | TypeSafe wire format: `state`, `questions`, `model` | TypeSafe `SystemOneResponse` |
| `GET /v1/models` | | the configured model |
| `POST /decide/{Model}` | `{"state": ...}` | the model |
| `POST /decide/{Model}/map` | `{"items": [state, ...]}` | list, one request |
| `POST /fn/{name}` | the function's arguments, e.g. `{"ticket": "...", "customer_tier": "pro"}` | the return model |
| `POST /fn/{name}/map` | `{"items": [...]}` | list, one request |
| `GET /health` | | status and target names |

Typed routes validate input and publish their schemas at `/docs` and `/openapi.json`. These two
pages do not require the token, so anyone who can reach the server can read the target schemas.

`/v1/systemone` makes the server a stand-in for the TypeSafe API. Unmodified `jev` and
`typesafe_sdk` code works against it:

```sh
TYPESAFE_BASE_URL=http://127.0.0.1:8000 TYPESAFE_API_KEY=anything python my_jev_app.py
```

The SDK's default timeout is 10s, which a thinking model can exceed. Use `--no-thinking` or a
faster model.

Server options: `--host` (`JEV2STRUCTURED_HOST`, default `127.0.0.1`), `--port`
(`JEV2STRUCTURED_PORT`, default `8000`), and `--token` (`JEV2STRUCTURED_TOKEN`), which requires
`Authorization: Bearer <token>` on every route except `/health`, `/docs` and `/openapi.json`.
Error codes: invalid input returns 422 (or 400 for input jev rejects), a bad or missing model
reply returns 502, an upstream endpoint failure returns 502, and any other server error returns
500 without details.

### run

Input comes from a file or stdin (`-`, the default), never from flags:

```sh
echo "I was charged twice. Fix this NOW." | uv run jev2structured run examples.triage:Triage
uv run jev2structured run examples.triage:triage request.json      # {"ticket": ..., "customer_tier": ...}
uv run jev2structured run examples.triage:triage tickets.jsonl --map --indent 0
```

- A model target takes the state as JSON, or as plain text when the input does not parse as JSON.
- An `@fn` target takes a JSON object of arguments. A function with one required argument also
  accepts the bare value.
- `--map` takes a JSON array or JSON Lines and answers every item in one request.
- The output is JSON on stdout. Errors print one `error:` line to stderr and exit with code 1.

Endpoint options shared by both commands: `--model/-m` (`JEV2STRUCTURED_MODEL`), `--base-url`
(`OPENAI_BASE_URL`), `--api-key` (`OPENAI_API_KEY`), `--thinking/--no-thinking`
(`JEV2STRUCTURED_THINKING`), `--reasoning` (`JEV2STRUCTURED_REASONING`) and `--answers`
(`JEV2STRUCTURED_ANSWERS`, `labels` or `probabilities`) and `--temperature`
(`JEV2STRUCTURED_TEMPERATURE`, default `0`, `none` to omit it). A target module
that calls `configure()` at import time overrides them.

## Question mapping

Two answer modes, chosen with `answers=`.

`answers="labels"`: the model picks one value per question, and every answer is certain.

| Jev question | JSON schema property | Rebuilt answer |
|---|---|---|
| Noul (`bool`) | `boolean` | `noul` = 1.0 or 0.0 |
| Choice (`Literal`, `Enum`) | `string`, `enum` = labels | selected label, one-hot probabilities |
| Score (`int`/`float` range) | `string`, `enum` = level labels (`integer` index if labels collide) | `score` = level index |

`answers="probabilities"`: the model states a probability for every option, and the answers
follow the System One definitions.

| Jev question | JSON schema property | Rebuilt answer |
|---|---|---|
| Noul | object `{"yes": p, "no": p}` | `noul` = p(yes) |
| Choice | object with one number per label | most probable label, `confidence` = its probability |
| Score | object `{"0": p, "1": p, ...}` over levels | `score` = probability-weighted mean level |

jev then behaves as it does against Jev: `bool_threshold` compares against p(yes), `int` fields
round the expected score, and `float` fields interpolate between levels. A distribution within
0.02 of summing to 1 is rescaled. Anything else, such as a wrong sum, a value outside [0, 1] or a
missing option, raises `StructuredOutputError`; nothing is repaired or invented.

Each question's instructions and level descriptions appear both in the schema `description`
and in the user message, because some servers ignore schema descriptions. Batched `.map` keys
such as `0:department` are sanitized to `0_department`.

## Client options

`StructuredClient` / `AsyncStructuredClient` / `configure` accept:

- `model`: model name. A `model=` on `@fn` or `__jev_model__` takes precedence. Jev names (`jev-*`)
  are ignored, and the fallback is `$JEV2STRUCTURED_MODEL`.
- `base_url`, `api_key`: passed to the OpenAI SDK. A custom `base_url` without a key gets a
  placeholder key.
- `openai_client`: a preconfigured `OpenAI` / `AsyncOpenAI` (clients only, not `configure`).
- `reasoning=True`: adds a `_reasoning` string property, generated before the answers.
- `thinking=False`: sends `reasoning_effort="none"`, which turns thinking off on OpenAI reasoning
  models and Ollama thinking models. On `qwen3.8:27b` via Ollama this cut a trivial call from
  27s to under 1s. The default `None` sends nothing, because non-reasoning models such as gpt-4.1
  reject the parameter. Ollama's `/v1` ignores `extra_body={"think": False}`.
- `answers`: `"labels"` (default) or `"probabilities"`; see [Question mapping](#question-mapping).
  Probabilities produce 4 to 5x the output tokens.
- `temperature`: default `0`. A decision should not be a dice roll, and Ollama's default
  sampling cost `qwen3.8:27b` 4.7 points of accuracy on JevBench. `None` sends no temperature,
  which OpenAI reasoning models require.
- `system_prompt`: replaces the default system prompt.
- `completion_kwargs`: extra `chat.completions.create` arguments (`temperature`, `seed`,
  `extra_body`, ...).

Invalid or incomplete replies raise `StructuredOutputError`.

## Benchmark

[JevBench](https://github.com/fstandhartinger/jevbench), run through its own `typesafe` adapter
against `j2s serve` without changes, on its 231 public items (easy 48, standard 72, hard 111).
Ollama with thinking off. Scored by JevBench's summarizer. "compat" is JevBench's own
`openai_compat` adapter on the same model. Jev 1.13.0 is JevBench's published result on the same
items. ECE and Brier are over all 231 items, and latency is on a local network.

To reproduce, start `j2s serve --model <model> --no-thinking` and run JevBench's `typesafe`
adapter with `TYPESAFE_BASE_URL=http://127.0.0.1:8000` (add `--answers probabilities` to the
server for the probabilities rows).

```
system                            acc    hard   ECE    Brier  p50s  p95s  invalid
j2s labels         qwen3:4b       0.645  0.387  0.355  0.710  0.18  0.72  0
j2s probabilities  qwen3:4b       0.619  0.351  0.255  0.631  0.52  1.19  5
compat             qwen3:4b       0.641  0.405  0.204  0.557  0.46  1.20  0
j2s labels         qwen3.8:27b    0.861  0.721  0.139  0.277  0.99  4.88  0
j2s probabilities  qwen3.8:27b    0.870  0.739  0.097  0.238  2.09  6.07  1
compat             qwen3.8:27b    0.870  0.748  0.089  0.241  1.89  5.87  0
Jev 1.13.0 (published)            0.866  0.730  -      -      0.67  0.80  0
```

- On a capable model, `probabilities` matches JevBench's reference adapter and Jev's public-item
  accuracy, and it has the best calibration j2s offers. Use it when you read probabilities or
  set `bool_threshold`.
- `labels` is about 2x faster and never produces an invalid answer. It is the better choice for
  small models, which state poor distributions (5 invalid on `qwen3:4b`).
- These are public items only. JevBench's official score also uses sealed held-out items, and
  the public half may be in a model's training data.

[`bench/README.md`](bench/README.md) has the full method and the scripts to re-run it. It also
compares local decision models (`tev1`, Nimble) and throughput on two GPUs, and lists the pitfalls
that skewed early measurements.

## Differences from Jev

- **Probabilities are stated, not calibrated.** In `labels` mode every answer is certain, so
  `bool_threshold` has no practical effect and float scores land exactly on a level. In
  `probabilities` mode the numbers are the model's own stated beliefs, written as JSON. They
  have the System One format but not Jev's calibration: they tend to be coarse (0.05, 0.8,
  0.95), and confidence-gated routing will work worse than on Jev.
- **`confidence` is j2s's definition:** the top probability. The TypeSafe API does not define how
  Jev computes it.
- **Depends on jev 0.3.** Only jev's public API is used (`jev.fn(client=...)`, `jev.BaseModel`).
  The clients subclass `typesafe_sdk.TypeSafeClient` and replace `system_one`.

## Development

```sh
git clone https://github.com/rhiza-fr/jev2structured
cd jev2structured
uv sync
uv run pytest
uv run pyright
```

The tests use a fake chat-completions client and need no network.

## License

MIT. See [LICENSE](LICENSE).
