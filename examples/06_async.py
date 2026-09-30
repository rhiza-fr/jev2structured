"""06: async functions and running decisions concurrently.

`async def` functions decorated with @jev.fn are awaited; `jev.adecide` is
the async form of `decide`. Independent decisions can run at the same time.

    uv run python examples/06_async.py
"""

import asyncio
import os

from pydantic import BaseModel

import jev2structured as jev

jev.configure(
    base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"),
    model=os.environ.get("JEV2STRUCTURED_MODEL", "qwen3:4b"),
    thinking=False,
)


class Sentiment(BaseModel):
    positive: bool


@jev.fn
async def sentiment(review: str) -> Sentiment:
    """Product review: {{ review }}"""
    return sentiment.state()


async def main() -> None:
    reviews = ["Works perfectly, love it.", "Broke after two days.", "Great value for money."]
    results = await asyncio.gather(*(sentiment(r) for r in reviews))
    print([r.positive for r in results])
    # [True, False, True]

    print(await jev.adecide("Terrible support, never again.", Sentiment))
    # positive=False


asyncio.run(main())
