"""Throughput of a decision model (Tev, Nimble) behind Ollama's native /v1/systemone.

    uv run python bench/throughput_systemone.py tev1:4b --hosts http://host:11435=2,http://host:11436=1 --conc 8,16,32 --max-chars 5000

Each request is one jevbench decision (its state plus one typed question).
Requests go to the host with the fewest outstanding requests per unit of
weight (weighted least-connections, like nginx least_conn), so no proxy is
needed. A unique id in every state stops the server reusing a cached prompt.
--max-chars skips long states, e.g. those over tev1's 2,050-token limit,
whose instant refusals would otherwise inflate decisions/s.
"""

import argparse
import asyncio
import json
import statistics
import time
import uuid

import httpx
from _paths import TASKS

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--hosts", required=True, help="URL[=weight],...")
ap.add_argument("--conc", default="1,4,8,16")
ap.add_argument("-n", type=int, default=120)
ap.add_argument("--max-chars", type=int, default=0, help="skip states longer than this (0 = keep all)")
args = ap.parse_args()

HOSTS: list[tuple[str, float]] = []
for part in args.hosts.split(","):
    url, _, w = part.partition("=")
    HOSTS.append((url, float(w or 1)))


def load_items() -> list[dict]:
    rows = []
    for name in ("easy", "original", "hard"):
        rows += [
            json.loads(label) for label in (TASKS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if label.strip()
        ]
    if args.max_chars:
        rows = [r for r in rows if len(json.dumps(r["state"], ensure_ascii=False)) <= args.max_chars]
    step = max(1, len(rows) // args.n)
    return rows[::step][: args.n]


def with_nonce(state):
    tag = uuid.uuid4().hex[:12]
    if isinstance(state, str):
        return f"[ref {tag}] {state}"
    if isinstance(state, dict):
        return {"_ref": tag, **state}
    return [{"_ref": tag}, *state]


class Balancer:
    """Weighted least-outstanding-requests; `only` pins every request to one host."""

    def __init__(self, only: str | None = None) -> None:
        self.only = only
        self.active = {url: 0 for url, _ in HOSTS}

    def pick(self) -> str:
        url = self.only or min(HOSTS, key=lambda h: (self.active[h[0]] + 1) / h[1])[0]
        self.active[url] = self.active.get(url, 0) + 1
        return url

    def done(self, url: str) -> None:
        self.active[url] -= 1


async def one(client: httpx.AsyncClient, bal: Balancer, item: dict, sem: asyncio.Semaphore) -> dict:
    async with sem:
        host = bal.pick()
        body = {"model": args.model, "state": with_nonce(item["state"]), "questions": {"decision": item["question"]}}
        t = time.perf_counter()
        try:
            r = await client.post(f"{host}/v1/systemone", json=body)
        finally:
            bal.done(host)
        return {"lat": time.perf_counter() - t, "ok": r.status_code == 200, "host": host}


async def main() -> None:
    items = load_items()
    async with httpx.AsyncClient(timeout=900) as client:
        for url, _ in HOSTS:  # warm (load) the model on every host
            await one(client, Balancer(only=url), items[0], asyncio.Semaphore(1))
        print(f"model={args.model} hosts={args.hosts} decisions={len(items)}")
        print(f"{'conc':>4} {'dec/s':>7} {'lat_p50':>7} {'lat_p95':>7} {'refused':>7}  requests per host")
        for conc in (int(c) for c in args.conc.split(",")):
            bal = Balancer()
            sem = asyncio.Semaphore(conc)
            t = time.perf_counter()
            res = await asyncio.gather(*(one(client, bal, it, sem) for it in items))
            wall = time.perf_counter() - t
            ok = [r for r in res if r["ok"]]
            lat = sorted(r["lat"] for r in ok)
            share = " ".join(f"{u.rsplit(':', 1)[1]}:{sum(r['host'] == u for r in res)}" for u, _ in HOSTS)
            print(
                f"{conc:>4} {len(ok) / wall:>7.2f} {statistics.median(lat):>7.2f} {lat[int(0.95 * (len(lat) - 1))]:>7.2f} "
                f"{len(res) - len(ok):>7}  {share}",
                flush=True,
            )


asyncio.run(main())
