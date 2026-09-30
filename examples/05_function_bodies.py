"""05: what the function body can do (no model call needed to run the tests).

The body of an @jev.fn function always runs. It can:

  * return fn.state()        use the rendered docstring as the state;
  * return fn.state(value)   build the state in Python (loops, formatting, ...);
  * return Model(...)        answer directly and skip the model call.

`jev.builder(fn)` runs just the body, so you can unit-test how the state is
built without an endpoint.

    uv run python examples/05_function_bodies.py
"""

import os

from pydantic import BaseModel

import jev2structured as jev

jev.configure(
    base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"),
    model=os.environ.get("JEV2STRUCTURED_MODEL", "qwen3:4b"),
    thinking=False,
)


class Verdict(BaseModel):
    any_refund_request: bool


@jev.fn
def check_inbox(messages: list[str]) -> Verdict:
    """Documentation only: this body builds the state itself."""
    if not messages:
        return Verdict(any_refund_request=False)  # obvious answer: no model call
    numbered = "\n".join(f"[{i}] {m}" for i, m in enumerate(messages))
    return check_inbox.state(f"Customer inbox:\n{numbered}")


# Test the state builder without calling the model:
marker = jev.builder(check_inbox)(["Hi", "Please refund me"])
print(jev.state_payload(marker))
# Customer inbox:
# [0] Hi
# [1] Please refund me

print(check_inbox([]))
# any_refund_request=False           answered by the body, no request sent

print(check_inbox(["Hi there", "I want my money back for order 1234"]))
# any_refund_request=True
