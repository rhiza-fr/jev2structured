"""04: probabilities instead of a single pick.

By default the model picks one answer per question ("labels"). With
answers="probabilities" it states a probability for every option instead,
and jev2structured returns Jev-style distributions:

  * bool fields become True when p(yes) >= bool_threshold (default 0.5),
    so the threshold now matters;
  * int/float scale fields use the probability-weighted average level.

Use a capable model for this mode: small models often state distributions
that do not sum to 1, which raises StructuredOutputError.

    uv run python examples/04_probabilities.py
"""

import os

from pydantic import BaseModel, Field

import jev2structured as jev

client = jev.StructuredClient(
    base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"),
    model=os.environ.get("JEV2STRUCTURED_MODEL", "qwen3:4b"),
    thinking=False,
    answers="probabilities",
)

TICKET = "My order is a week late. Not great, but no rush."


# 1. The raw answers, as Jev's System One API would return them.
response = client.system_one(
    TICKET,
    {
        "late": {"type": "noul", "instructions": "Is the customer reporting a late delivery?"},
        "mood": {"type": "score", "instructions": "How upset is the customer?", "criteria": ["calm", "annoyed", "furious"]},
    },
)
print(response.nouls["late"].noul)
# 1.0                        p(yes)
print(response.scores["mood"].probabilities, response.scores["mood"].score)
# {0: 0.5, 1: 0.5, 2: 0.0} 0.5     probability per level, and the expected level


# 2. The same thing through a typed function. The threshold is raised to 0.8:
#    "escalate" is only True when the model is at least 80% sure.
class Review(BaseModel):
    escalate: bool = Field(description="Should this go to a supervisor?")
    annoyance: float = Field(ge=0, le=1, json_schema_extra={"levels": ["calm", "annoyed", "furious"]})


@jev.fn(client=client, bool_threshold=0.8)
def review(ticket: str) -> Review:
    """{{ ticket }}"""
    return review.state()


print(review(TICKET))
# escalate=False annoyance=0.25      halfway between "calm" (0.0) and "annoyed" (0.5)
