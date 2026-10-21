"""Compare runs in bench/runs/ with jevbench's published per-item results on the same items.

    uv run python bench/compare.py                 # every run directory
    uv run python bench/compare.py j2s-27b tev1-4b # selected runs

Accuracy per tier, ECE (top-label, 10 bins, jevbench's own metric), Brier
(from jevbench's summary), latency, failures. Published rows come from
jevbench results/v1.2/jevbench-v1.2-per-task.json: their second per-item
field is LATENCY in seconds, not a confidence, so published rows have no ECE.
"""

import json
import sys

from _paths import JEVBENCH, RUNS, use_jevbench

use_jevbench()
from jevbench.metrics import ece_top_label  # noqa: E402

PER_TASK = JEVBENCH / "results" / "v1.2" / "jevbench-v1.2-per-task.json"
PUBLISHED = ["jev-1.13.0", "simplejev-qwen3.8-27b", "system-one-sg"]
TIERS = {"easy": "easy", "original": "standard", "hard": "hard"}


def tier(task_id: str) -> str:
    return TIERS[task_id.split("-", 1)[0]]


def pct(values: list[float], q: float) -> float | None:
    v = sorted(values)
    return v[min(int(q * len(v)), len(v) - 1)] if v else None


def row(name, outcomes, conf_pairs, lat, brier, fails):
    by = {t: [ok for tid, ok in outcomes.items() if tier(tid) == t] for t in ("easy", "standard", "hard")}
    return {
        "system": name,
        "n": len(outcomes),
        "acc": sum(outcomes.values()) / len(outcomes),
        **{t: (sum(v) / len(v) if v else None) for t, v in by.items()},
        "ece": ece_top_label(conf_pairs)["ece"] if conf_pairs else None,
        "brier": brier,
        "p50": pct(lat, 0.5),
        "p95": pct(lat, 0.95),
        "fails": fails,
    }


def main() -> None:
    labels = sys.argv[1:] or sorted(p.name for p in RUNS.iterdir() if (p / "results.jsonl").exists())
    rows, ids = [], set()
    for label in labels:
        recs = [json.loads(label) for label in (RUNS / label / "results.jsonl").open(encoding="utf-8") if label.strip()]
        outcomes = {r["task_id"]: bool(r["correct"]) for r in recs}
        ids |= set(outcomes)
        pairs = [(max(r["probs"].values()), bool(r["correct"])) for r in recs if r.get("valid") and r.get("probs")]
        summary_path = RUNS / label / "summary.json"
        brier = json.loads(summary_path.read_text(encoding="utf-8")).get("brier_mean") if summary_path.exists() else None
        rows.append(
            row(label, outcomes, pairs, [r["latency_s"] for r in recs if r["ok"]], brier, sum(not r["ok"] for r in recs))
        )

    per_task = json.loads(PER_TASK.read_text(encoding="utf-8"))
    for key in PUBLISHED:
        sysd = per_task["systems"][key]
        tasks = {tid: v for tid, v in sysd["public_tasks"].items() if tid in ids}
        outcomes = {tid: v[0] == "c" for tid, v in tasks.items() if v[0] != "n"}
        lat = [v[1] for v in tasks.values() if isinstance(v[1], (int, float))]
        rows.append(row(f"[pub] {sysd['display']}", outcomes, [], lat, None, sum(v[0] == "f" for v in tasks.values())))

    f = lambda x, s=".3f": "-" if x is None else format(x, s)  # noqa: E731
    print(
        f"{'system':40} {'n':>4} {'acc':>6} {'easy':>6} {'std':>6} {'hard':>6} {'ECE':>6} {'Brier':>6} {'p50s':>6} {'p95s':>6} {'fail':>4}"
    )
    for r in rows:
        print(
            f"{r['system'][:40]:40} {r['n']:>4} {f(r['acc'])} {f(r['easy'])} {f(r['standard'])} {f(r['hard'])} "
            f"{f(r['ece'])} {f(r['brier'])} {f(r['p50'], '.2f'):>6} {f(r['p95'], '.2f'):>6} {r['fails']:>4}"
        )


main()
