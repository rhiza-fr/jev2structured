"""Targets for the command line (`j2s run`) and the HTTP server (`j2s serve`).

A target is a pydantic model class (input: a state) or an @jev.fn function
(input: its arguments), named as `package.module:attribute`. Settings come
from the environment, e.g.:

    export OPENAI_BASE_URL=http://localhost:11434/v1 JEV2STRUCTURED_MODEL=qwen3:4b JEV2STRUCTURED_THINKING=false

Answer once, from stdin (plain text is taken as the state):

    echo "I was charged twice. Fix this NOW." | uv run j2s run examples.triage:Triage --indent 0
    # {"department": "billing", "is_urgent": true, "frustration": 2, "heat": 1.0, "team": "payments"}

A function target takes its arguments as a JSON object:

    echo '{"ticket": "Where is my invoice?", "customer_tier": "pro"}' | uv run j2s run examples.triage:triage --indent 0
    # {"department": "billing", "is_urgent": false, "frustration": 0, "heat": 0.0, "team": "payments"}

Many inputs in one request (JSON Lines or a JSON array) with --map:

    printf '"CONGRATULATIONS! You won a free cruise. Click here to claim."\\n"Lunch at 1pm?"\\n' | uv run j2s run examples.triage:Spam --map --indent 0
    # [{"is_spam": true}, {"is_spam": false}]

Serve all three as typed HTTP routes (docs at http://127.0.0.1:8000/docs):

    uv run j2s serve examples.triage:triage examples.triage:Triage examples.triage:Spam
    curl -s localhost:8000/decide/Spam -H 'content-type: application/json' -d '{"state": "Lunch at 1pm?"}'
    # {"is_spam":false}
"""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

import jev2structured as jev


class Team(Enum):
    PAYMENTS = "payments"
    PLATFORM = "platform"
    GROWTH = "growth"


class Triage(BaseModel):
    """Route a customer support ticket."""

    department: Literal["billing", "technical", "sales"]
    is_urgent: bool = Field(description="Does the customer need a reply today?")
    frustration: int = Field(ge=0, le=2)
    heat: float = Field(ge=0, le=1, json_schema_extra={"levels": ["cold", "warm", "hot"]})
    team: Team


@jev.fn
def triage(ticket: str, customer_tier: Literal["free", "pro", "enterprise"] = "free") -> Triage:
    """A support ticket from a {{ customer_tier }} customer:

    {{ ticket }}
    """
    return triage.state()


class Spam(jev.BaseModel):
    """Is this message spam?"""

    is_spam: bool = Field(description="Is this message unsolicited advertising or a scam?")
