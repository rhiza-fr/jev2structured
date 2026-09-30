"""03: a decision as a typed Python function.

`@jev.fn` turns a function signature into a decision. The docstring is a
Jinja2 template filled with the arguments; the return annotation is the
answer model. Callers see an ordinary typed function.

    uv run python examples/03_decorated_function.py
"""

import os
from typing import Literal

from pydantic import BaseModel, Field

import jev2structured as jev

jev.configure(
    base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"),
    model=os.environ.get("JEV2STRUCTURED_MODEL", "qwen3:4b"),
    thinking=False,
)


class Routing(BaseModel):
    queue: Literal["billing", "technical", "sales"]
    needs_human: bool = Field(description="Should a human agent take over instead of the bot?")


@jev.fn
def route(ticket: str, tier: Literal["free", "pro", "enterprise"] = "free") -> Routing:
    """A support ticket from a {{ tier }} customer:

    {{ ticket }}
    """
    return route.state()  # "use the rendered docstring as the state"


print(route("The app crashes when I upload a PDF.", tier="enterprise"))
# queue='technical' needs_human=True

print(route("How do I change my password?"))
# queue='technical' needs_human=False

# Many inputs, ONE request: .map sends every item and all their questions
# together and returns the answers in input order.
print(route.map(["Refund my duplicate charge", "We want to buy 50 more licences, who do I talk to?"]))
# [Routing(queue='billing', needs_human=False), Routing(queue='sales', needs_human=False)]
