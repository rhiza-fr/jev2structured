# Examples

Run them in order; each file shows one idea and lists the output it printed as comments.

| File | Shows |
|---|---|
| `01_decide.py` | The smallest decision: a model class plus `decide(text, Model)` |
| `02_field_types.py` | Every supported field type and the question it becomes |
| `03_decorated_function.py` | `@jev.fn`: a typed function whose docstring is the prompt; `.map` batching |
| `04_probabilities.py` | `answers="probabilities"`: distributions, `bool_threshold`, in-between scores |
| `05_function_bodies.py` | Building the state in Python, answering without a call, testing with `builder` |
| `06_async.py` | Async functions and concurrent decisions |
| `07_existing_jev_code.py` | Unmodified `jev` code against `j2s serve` |
| `triage.py` | Targets for the `j2s run` / `j2s serve` command line, with example commands |

```sh
uv run python examples/01_decide.py
```

The scripts default to a local Ollama (`http://localhost:11434/v1`) and `qwen3:4b`. Point them
elsewhere with the environment:

```sh
OPENAI_BASE_URL=http://my-server:11434/v1 JEV2STRUCTURED_MODEL=qwen3.8:27b uv run python examples/02_field_types.py
```

The expected outputs were recorded with `qwen3:4b` on Ollama at temperature 0 (the default).
Other models, and sometimes other hardware, can answer borderline cases differently. Small
models are also less reliable when many items share one `.map` request: keep batched texts
explicit, or use a larger model.
