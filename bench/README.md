# Benchmarking notes

How jev2structured and local Jev-style models were measured on 2026-09-30, the results, and
what went wrong along the way. Everything here can be re-run; the raw runs live in `bench/runs/`
(gitignored).

## Setup

```sh
git clone https://github.com/fstandhartinger/jevbench bench/jevbench   # gitignored
uv sync
```

- `run_jevbench.py`: jevbench over its 231 public items (easy 48, standard 72, hard 111), then
  summarize. Adapters:
  - `typesafe` for any `/v1/systemone` server: `j2s serve`, Ollama 0.35+ with a Tev or Nimble
    model, or Jev.
  - `openai_compat`, jevbench's own chat-completions baseline, where the model states a
    probability per option.
- `compare.py`: one table over all runs, next to jevbench's published per-item results on the
  same items.
- `throughput_chat.py`: decisions/s for a general model on Ollama's native `/api/chat` (as j2s
  uses it), with server-side prefill and decode rates.
- `throughput_systemone.py`: decisions/s for Tev/Nimble on `/v1/systemone` across several hosts,
  with weighted least-connections.
- `host/`: start and stop one native `ollama serve` per GPU, and a weighted nginx config.
- `winshim/fcntl.py`: jevbench is Linux-only (`fcntl`). The scripts add this no-op stub on
  Windows. That is safe only because runs are serial and single-process.

Examples:

```sh
# j2s in front of a model, benchmarked through its System One API
OPENAI_BASE_URL=http://host:11434/v1 uv run j2s serve --model qwen3.8:27b --no-thinking --answers probabilities --port 8000
uv run python bench/run_jevbench.py j2s-probs-27b --adapter typesafe --endpoint http://127.0.0.1:8000 --model qwen3.8:27b

# jevbench's own baseline on the same model
uv run python bench/run_jevbench.py compat-27b --adapter openai_compat --endpoint http://host:11434/v1 \
    --model qwen3.8:27b --request-options '{"reasoning_effort": "none"}'

# a native decision model through Ollama 0.35+
uv run python bench/run_jevbench.py tev1-4b --adapter typesafe --endpoint http://host:11435 --model tev1:4b

uv run python bench/compare.py
```

`run_jevbench.py` differs from `jevbench.cli run` in one respect. When Ollama refuses a prompt over
a model's token limit, it returns HTTP 400 ("input is never truncated"); the script reports that as
HTTP 422. That is jevbench's own rule for a system refusing an input: scored as wrong, and not
counted towards its stop-after-three-errors rule. Without it, a `tev1` run stops at the first long
hard items.

## Accuracy and calibration (231 public items)

Hardware: RTX 5060 Ti 16 GB. Ollama with thinking off and, unless noted, temperature 0. ECE is
jevbench's top-label ECE (10 bins) and Brier comes from its summarizer; both are over all 231
items. Latency was measured on the local network. The `[pub]` rows are jevbench's published
results on the same items, with latency measured over the internet.

```
system                              run label            acc    std    hard   ECE    Brier  p50s  failed
qwen3:4b    j2s labels              j2st0-qwen3-4b       0.645  0.806  0.387  0.355  0.710  0.18  0
qwen3:4b    j2s probabilities       j2spt0-qwen3-4b      0.619  0.792  0.351  0.255  0.631  0.52  5 invalid
qwen3:4b    jevbench compat         compat-qwen3-4b      0.641  0.778  0.405  0.204  0.557  0.46  0
tev1:0.8b   Ollama System One       tev1full-0.8b        0.567  0.722  0.279  0.125  0.457  0.08  36 too long
tev1:4b     Ollama System One       tev1full-4b          0.688  0.944  0.387  0.098  0.279  0.12  36 too long
nimble 9B   Ollama System One       nimblefull-9b        0.792  0.931  0.613  0.122  0.292  0.23  0
qwen3.8:27b j2s labels              j2st0-qwen3.8-27b    0.861  0.986  0.721  0.139  0.277  0.99  0
qwen3.8:27b j2s probabilities       j2spt0-qwen3.8-27b   0.870  0.986  0.739  0.097  0.238  2.09  1 invalid
qwen3.8:27b jevbench compat         compat-qwen3.8-27b   0.870  0.972  0.748  0.089  0.241  1.89  0
[pub] Jev 1.13.0                                         0.866  0.986  0.730  -      -      0.67  0
[pub] SimpleJev Qwen3.8-27B                              0.866  0.972  0.739  -      -      1.11  0
```

The easy tier is 100% (or 97.9%) for every system. Earlier runs, kept for the record:

- `j2s-*` and `j2sp-*`: labels and probabilities modes before j2s sent `temperature: 0`.
- `compat-*`: jevbench's baseline (its adapter always sends temperature 0).

Hard tier, split by whether the item fits within `tev1`'s 2,050-token limit:

```
                      75 short hard items   36 long hard items
tev1:4b               0.573                 0.000 (refused)
nimble 9B             0.600                 0.639
qwen3.8:27b probs     0.747                 0.722
```

What it shows:

- **On a capable model, j2s probabilities mode matches both jevbench's reference adapter and
  Jev's public-item accuracy.** It also has the best calibration j2s offers.
- **Labels mode is about 2x faster, never returns an invalid answer, and suits small models.**
  Those often state distributions that don't sum to 1.
- **`tev1:4b` is the speed and calibration pick for short, routine decisions** (94.4% on standard
  items). It refuses about 16% of jevbench items as too long and is weak on hard reasoning.
- **Nimble has no length problem** (8K context) and sits between `tev1` and 27B.
- **These are public items only.** jevbench's official score also uses sealed items, and the public
  half may be in the models' training data.

## Throughput

The same jevbench decisions, one per request, with a unique id in each so nothing comes from
Ollama's prompt cache. Native `ollama serve` 0.35 per GPU: RTX 5060 Ti with 4 slots, RTX 3060 with
1 slot (it is also the display GPU).

```
model        setup                               peak dec/s   p50 / p95 at peak
tev1:4b      5060 Ti (4 slots)                   13.1         0.30 / 0.34 s
tev1:4b      3060 (1 slot)                        5.9         0.34 / 0.43 s
tev1:4b      both, weighted 2:1                  18.9         0.43 / 0.48 s
nimble 9B    5060 Ti (4 slots)                    8.3         0.48 / 0.55 s
nimble 9B    3060 (1 slot)                        0.9         2.17 / 3.19 s
nimble 9B    both, weighted 2:1                   8.1         (3060 drags it down)
qwen3:4b j2s both, 4+1 slots, weighted (0.33.2)   6.7         0.76 / 2.94 s at conc 8
```

qwen3:4b through j2s, per card (Ollama 0.33.2, `num_ctx` 8192):

```
5060 Ti  1 slot 3.7 dec/s   4 slots 4.3
3060     1 slot 2.0         4 slots 1.2 (worse at every concurrency)
```

What it shows:

- **Prompt processing is compute-bound.** jevbench prompts average about 750 input tokens and 12
  output tokens. Extra parallel slots help the fast card moderately and hurt the slow one.
- **Weight the proxy by each card's measured throughput.** Plain `least_conn` treats unequal GPUs
  as equal. Configs are in `host/`.
- **Run Nimble on the 16 GB card only.** On the 3060 it is about 7x slower per request than on the
  5060 Ti. Probably part of it runs on the CPU next to the display's VRAM; that wasn't verified.
- **`/v1/systemone` takes up to 64 questions per request.** When several questions share one state,
  the state is read once and decisions/s go up. This wasn't measured.

## Things that went wrong (read before measuring again)

Settings and serving:

- **Temperature.** Ollama model files carry their own defaults (qwen3 uses `temperature 0.6`).
  Before j2s sent `temperature: 0`, 27B lost 4.7 to 6 accuracy points.
- **Thinking.** On Ollama's `/v1`, only `reasoning_effort: "none"` turns thinking off;
  `extra_body={"think": false}` is ignored. With thinking on, one call took 27 s instead of 0.8 s.
  Newer qwen3:4b weights ignore suppression altogether; the store keeps the older blob
  `sha256-163553...`.
- **`num_ctx` truncates silently.** A prompt longer than `num_ctx` is cut (to about 1,026 tokens at
  `num_ctx` 2048) and the answer is still valid JSON. Size it above your longest state. Tev on
  `/v1/systemone` refuses instead of truncating.
- **`OLLAMA_NUM_PARALLEL` from the Ollama UI does not reach a console `ollama serve`.** VRAM tells you
  the truth: each slot adds `num_ctx` worth of KV cache.
- **The Docker stack with a Windows bind-mounted model store is unusable for timing.** Every request
  spent 2 to 20 s reading model metadata through the WSL2 file boundary (`/api/show` took 8 to
  23 s). Native processes take about 0.1 s. Separately, Ollama 0.35's `llama-server` keeps up to
  8 GiB of host-RAM prompt cache per loaded model; `LLAMA_ARG_CACHE_RAM=0` turns it off.
- **Docker Desktop cannot pull images over SSH.** Its credential helper needs the interactive logon.
- **nginx `proxy_read_timeout 120s` is shorter than loading a 27B model** (HTTP 504).

Measurement:

- **The prompt cache inflates throughput.** Re-sending the same prompts at each concurrency level
  looked like a 3x speed-up; that was cache hits. The sweep scripts put a unique id in every
  request.
- **`.map` batching hurts small models on terse inputs.** qwen3:4b called "CONGRATULATIONS you won
  a cruise" spam alone but not inside a batch.
- **jevbench's published per-task file stores `[outcome, latency_s]`, not `[outcome, confidence]`.**
  Don't compute ECE from it.
- **Ollama's System One `confidence` is not the top probability** (0.22 against a top probability
  of 0.65 in one answer). j2s defines it as the top probability.

## Cost context (from jevbench's v1.4.2.2 board and public prices)

Per 1,000 decisions:

- **Jev 1.13:** $0.040 ($0.042 per million input tokens, output free).
- **GPT-6 Luna (low effort):** $0.127, about 3.2x Jev, with far higher Intelligence (95.8 vs 53.1)
  and calibration (92.0 vs 76.3), but 1.4 s median latency.
- **DeepSeek V4.1 Flash:** $0.59 with thinking on (measured by jevbench). About $0.12 is estimated
  with thinking off, from our token counts; that wasn't measured. It only supports `json_object`,
  not `json_schema`, so j2s would need a fallback.

No public OpenAI-style API on that board matches Jev's price.

## Open

- **No local measurement with `num_ctx` controlled from j2s.** j2s uses `/v1`, which can't set
  `num_ctx` per request.
- **Routing between models isn't built.** The natural next step is `tev1` or Nimble first,
  escalating to 27B through j2s on long inputs or low confidence.
- **Several questions per `/v1/systemone` request** haven't been measured.
