"""01: the smallest possible decision.

A pydantic model describes the answer you want; `decide` asks the model to
fill it in about a piece of text (the "state") and returns a validated
instance. No prompt to write, no JSON to parse.

    uv run python examples/01_decide.py

Needs an OpenAI-compatible endpoint. Defaults to a local Ollama; override with
OPENAI_BASE_URL and JEV2STRUCTURED_MODEL.
"""

import os

from pydantic import BaseModel, Field

import jev2structured as jev

jev.configure(
    base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"),
    model=os.environ.get("JEV2STRUCTURED_MODEL", "qwen3:4b"),
    thinking=False,  # thinking models answer ~10x faster without it
)


class Spam(BaseModel):
    # Each field becomes one question. The description is the question text.
    is_spam: bool = Field(description="Is this message unsolicited advertising or a scam?")


print(jev.decide("CONGRATULATIONS! You won a free cruise. Click here to claim.", Spam))
# is_spam=True

print(jev.decide("Are we still on for lunch at 1pm tomorrow?", Spam))
# is_spam=False
