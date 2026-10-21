"""Run jevbench over its 231 public items and summarize, in one command.

    uv run python bench/run_jevbench.py LABEL --adapter typesafe --endpoint http://127.0.0.1:8000 --model qwen3:4b
    uv run python bench/run_jevbench.py LABEL --adapter openai_compat --endpoint http://host:11434/v1 --model qwen3.8:27b \
        --request-options '{"reasoning_effort": "none"}'

`typesafe` talks to any /v1/systemone server: `j2s serve`, Ollama 0.35+ with a
Tev/Nimble model, or Jev itself. `openai_compat` is jevbench's own baseline
(the model states a probability per option) against a chat-completions endpoint.

Difference from `jevbench.cli run`: a /v1/systemone server that refuses a
prompt as too long with HTTP 400 ("... expected 1-2050 (input is never
truncated)", Ollama's Tev limit) is reported as HTTP 422. That is jevbench's
own rule for "the system refusing this input": scored as a wrong answer
instead of counting towards the stop-after-three-errors rule.

Results go to bench/runs/LABEL/ (results.jsonl, summary.json, manifest.json, raw/).
"""

import argparse
import json
import os
import shutil
import sys

from _paths import RUNS, TASK_FILES, use_jevbench

use_jevbench()

from jevbench.adapters import OpenAICompatAdapter, TypeSafeAdapter  # noqa: E402
from jevbench.budget import Ledger  # noqa: E402
from jevbench.runner import Runner  # noqa: E402
from jevbench.summarize import summarize  # noqa: E402
from jevbench.tasks import dataset_hash, load_jsonl  # noqa: E402

LENGTH_REFUSAL = "(input is never truncated)"


class RefusalAwareTypeSafe(TypeSafeAdapter):
    def run(self, task):
        res = super().run(task)
        if res.status == 400 and LENGTH_REFUSAL in (res.error or ""):
            res.status = 422
        return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--adapter", choices=["typesafe", "openai_compat"], required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--request-options", default=None, help="openai_compat only: JSON merged into the request body")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    # The adapters read their key from these variables; local servers accept anything.
    os.environ.setdefault("TYPESAFE_API_KEY", "unused")
    os.environ.setdefault("OPENAI_COMPAT_API_KEY", "unused")

    out = RUNS / args.label
    shutil.rmtree(out, ignore_errors=True)
    (out / "raw").mkdir(parents=True)
    tasks = [t for f in TASK_FILES for t in load_jsonl(str(f))][: args.limit]

    kwargs = dict(endpoint=args.endpoint, model=args.model, price_input_per_m=0, price_output_per_m=0)
    if args.adapter == "typesafe":
        adapter = RefusalAwareTypeSafe(**kwargs)
    else:
        adapter = OpenAICompatAdapter(key_env="OPENAI_COMPAT_API_KEY", **kwargs)
        if args.request_options:
            adapter.request_options = json.loads(args.request_options)

    runner = Runner(adapter, Ledger(str(out / "ledger.jsonl"), cap_usd=15.0), raw_dir=str(out / "raw"))
    records = runner.run_all(tasks, results_path=str(out / "results.jsonl"))
    refused = sum(r["status_code"] == 422 for r in records)
    failed = sum(r["status"] == "failed" for r in records)
    print(f"[{args.label}] {len(records)}/{len(tasks)} attempted, {failed} failed ({refused} refused as too long)")

    summary = summarize(tasks, records, 0.0, headline_only=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({
        "run_label": args.label, "adapter": args.adapter, "endpoint": args.endpoint, "model": args.model,
        "request_options": json.loads(args.request_options) if args.request_options else {},
        "dataset_hash": dataset_hash(tasks), "n_attempted": len(records), "n_refused_too_long": refused,
    }, indent=2), encoding="utf-8")
    print(f"accuracy={summary['accuracy']:.3f} brier={summary['brier_mean']:.3f} -> {out}")
    sys.exit(0 if len(records) == len(tasks) else 3)


main()
