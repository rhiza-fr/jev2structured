"""Throughput of a general model behind Ollama's native /api/chat, as j2s would use it.

    uv run python bench/throughput_chat.py qwen3:4b 8192 --hosts http://host:11435,http://host:11436 --conc 1,2,4,8

Each request is one jevbench decision compiled by j2s (labels mode), sent
round-robin over the hosts. num_ctx is passed per request (the native API
allows it; /v1 does not). Reports decisions/s, latency, and the server's own
prefill (prompt) and decode rates. A unique prefix per request defeats
Ollama's prompt cache, as distinct real states would. Prompts longer than
num_ctx are SILENTLY truncated by Ollama: check the max_prompt column.
"""

import argparse
import asyncio
import itertools
import json
import statistics
import time
import uuid

import httpx
from _paths import TASKS

from jev2structured._schema import plan_request

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("num_ctx", type=int)
ap.add_argument("--hosts", default="http://localhost:11434")
ap.add_argument("--conc", default="1,2,4,8")
ap.add_argument("-n", type=int, default=48)
args = ap.parse_args()
HOSTS = args.hosts.split(",")


def load_plans() -> list:
    rows = []
    for name in ("original", "hard"):
        rows += [
            json.loads(label) for label in (TASKS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if label.strip()
        ]
    step = max(1, len(rows) // args.n)
    return [plan_request(r["state"], {"decision": r["question"]}) for r in rows[::step][: args.n]]


async def one(client: httpx.AsyncClient, host: str, plan, sem: asyncio.Semaphore) -> dict:
    async with sem:
        messages = [{"role": "system", "content": f"[{uuid.uuid4().hex}] " + plan.messages[0]["content"]}, *plan.messages[1:]]
        body = {
            "model": args.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "format": plan.response_format["json_schema"]["schema"],
            "options": {"temperature": 0, "num_ctx": args.num_ctx},
        }
        t = time.perf_counter()
        r = (await client.post(f"{host}/api/chat", json=body)).json()
        if "error" in r:
            raise RuntimeError(f"{host}: {r['error']}")
        return {
            "lat": time.perf_counter() - t,
            "prompt": r.get("prompt_eval_count", 0),
            "prompt_s": r.get("prompt_eval_duration", 0) / 1e9,
            "out": r.get("eval_count", 0),
            "out_s": r.get("eval_duration", 0) / 1e9,
        }


async def vram(client: httpx.AsyncClient) -> str:
    parts = []
    for host in HOSTS:
        ps = (await client.get(f"{host}/api/ps")).json().get("models", [])
        gb = sum(m["size_vram"] for m in ps if m["name"] == args.model) / 1e9
        parts.append(f"{gb:.2f}GB")
    return " + ".join(parts)


async def main() -> None:
    plans = load_plans()
    async with httpx.AsyncClient(timeout=900) as client:
        for host in HOSTS:  # load the model at this num_ctx on every host
            await one(client, host, plans[0], asyncio.Semaphore(1))
        print(f"model={args.model} num_ctx={args.num_ctx} hosts={len(HOSTS)} decisions={len(plans)} vram={await vram(client)}")
        print(
            f"{'conc':>4} {'dec/s':>6} {'lat_p50':>7} {'lat_p95':>7} {'prefill tok/s':>13} {'decode tok/s':>12} {'max_prompt':>10}"
        )
        for conc in (int(c) for c in args.conc.split(",")):
            sem = asyncio.Semaphore(conc)
            hosts = itertools.cycle(HOSTS)
            t = time.perf_counter()
            res = await asyncio.gather(*(one(client, next(hosts), p, sem) for p in plans))
            wall = time.perf_counter() - t
            lat = sorted(r["lat"] for r in res)
            pre = sum(r["prompt"] for r in res) / max(sum(r["prompt_s"] for r in res), 1e-9)
            dec = sum(r["out"] for r in res) / max(sum(r["out_s"] for r in res), 1e-9)
            print(
                f"{conc:>4} {len(res) / wall:>6.2f} {statistics.median(lat):>7.2f} {lat[int(0.95 * (len(lat) - 1))]:>7.2f} "
                f"{pre:>13.0f} {dec:>12.0f} {max(r['prompt'] for r in res):>10}",
                flush=True,
            )


asyncio.run(main())
