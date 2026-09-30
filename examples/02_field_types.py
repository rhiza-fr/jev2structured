"""02: every supported field type, and what each one asks.

The field's Python type decides the kind of question:

    bool                      yes/no question        -> True / False
    Literal["a", "b", ...]    pick one option        -> the option
    Enum                      pick one member        -> the member
    int  with Field(ge, le)   rate on a scale        -> a whole number in range
    float with Field(ge, le)  rate on a scale        -> a number in range

Anything else (str, lists, nested models, Optional) is rejected when the
class is defined, because a decision model picks answers; it does not write text.

    uv run python examples/02_field_types.py
"""

import os
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

import jev2structured as jev

jev.configure(
    base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"),
    model=os.environ.get("JEV2STRUCTURED_MODEL", "qwen3:4b"),
    thinking=False,
)


class Team(Enum):
    PAYMENTS = "payments"
    PLATFORM = "platform"
    GROWTH = "growth"


class Triage(BaseModel):
    # Literal: the model picks one of the listed strings.
    department: Literal["billing", "technical", "sales"]

    # bool with a description: the description is the exact question asked.
    is_urgent: bool = Field(description="Does the customer need a reply today?")

    # int with bounds: a 0..2 scale. Without a description, the field name is
    # the question ("frustration").
    frustration: int = Field(ge=0, le=2)

    # float with bounds and named levels: the model picks cold/warm/hot and
    # the answer is mapped onto 0.0 / 0.5 / 1.0.
    heat: float = Field(ge=0, le=1, json_schema_extra={"levels": ["cold", "warm", "hot"]})

    # Enum: like Literal, but you get the Enum member back.
    team: Team


print(jev.decide("I was charged twice this month. Fix this NOW.", Triage))
# department='billing' is_urgent=True frustration=2 heat=1.0 team=<Team.PAYMENTS: 'payments'>

print(jev.decide("Do you offer volume discounts for 500 seats?", Triage))
# department='sales' is_urgent=False frustration=0 heat=0.0 team=<Team.GROWTH: 'growth'>
