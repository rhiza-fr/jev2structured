"""07: run unmodified `jev` code against jev2structured's server.

`j2s serve` speaks TypeSafe's System One API, so code written for the real
Jev service works by pointing TYPESAFE_BASE_URL at it. Nothing in this file
imports jev2structured.

Terminal 1 (the server):

    OPENAI_BASE_URL=http://localhost:11434/v1 uv run j2s serve --model qwen3:4b --no-thinking --port 8000

Terminal 2:

    TYPESAFE_BASE_URL=http://127.0.0.1:8000 TYPESAFE_API_KEY=anything uv run python examples/07_existing_jev_code.py

The same works with `typesafe_sdk.TypeSafeClient` and with Ollama 0.35+'s own
/v1/systemone endpoint when the model is a Tev or Nimble decision model.
"""

from typing import Literal

import jev  # the original library, talking HTTP to the server above
from pydantic import BaseModel


class Triage(BaseModel):
    department: Literal["billing", "technical", "sales"]
    is_urgent: bool


@jev.fn
def triage(ticket: str) -> Triage:
    """Support ticket: {{ ticket }}"""
    return triage.state()


print(triage("The app crashes on every upload and our demo is in an hour!"))
# department='technical' is_urgent=True

print(jev.decide("Can I get an invoice copy for March?", Triage))
# department='billing' is_urgent=False
