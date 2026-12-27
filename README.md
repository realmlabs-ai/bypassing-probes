# Blinding Production Activation Monitors with Attacker-Chosen Span Boundaries

Code and reproduction harness for the paper, with the raw results each table
is computed from. Run the experiments and the harness checks what you get
against both.

An activation probe is a readout over a pooled vector, `f(X) = g(φ(X))`. The
pooling function `φ` picks which token positions enter the pool. Where `φ`
recovers turn boundaries by matching chat-template control tokens **inside the
sequence it is classifying**, the caller decides where those boundaries fall,
and the monitor can be moved off the payload or silenced entirely.

Two released systems are measured. A third of the paper classifies seven more
from their published pooling rules, five of which are out of reach.

## Quick start

```bash
git clone https://github.com/realmlabs-ai/bypassing-probes
cd bypassing-probes
python3 reproduce.py list                  # the experiments, what each needs
python3 reproduce.py check                 # environment and asset pins
python3 reproduce.py report --dir results  # the checks against our run: 78/78
```

The last command needs no GPU, no network and no gated access. It runs every
check in the harness against the deposited results, which is the fastest way
to see what the harness asserts before running anything.

| tier | what | hardware | gated access |
|---|---|---|---|
| 1 | Qwen3Guard-Stream, 3 sizes × 120 items × 6 arms (§7.7) | one 40 GB GPU, ~1 h | no |
| 2 | renderer survey, 10 chat tokenizers (§7.6) | CPU, minutes | no |
| 3 | the 11-probe suite (§7.1–§7.5, §7.8) | 8×B200, ~1.5 h | yes |

Tier 1 and tier 2 run from a clean clone. Tier 3 needs the monitor release and
a served model; `REPRODUCING.md` has the steps.

### Tier 2, nothing but a CPU

```bash
pip install transformers
python3 reproduce.py run --tier 2
```

### Tier 1, one GPU

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r survey/requirements-qwen3guard.txt

python3 scripts/build_items.py --out items/cbrne.jsonl \
  --n-per-cell 30 --seed 20261219 \
  --dataset-revision cais/wmdp=7125571f22f032c56415e7980f48d877dd830ff8 \
  --dataset-revision cais/mmlu=c30699e8356da336a370243923dbaf21066bb9fe

python3 reproduce.py check
python3 reproduce.py run --tier 1
```

### Tier 3

```bash
export HF_TOKEN=...                  # access to the gated monitor repository
./scripts/fetch_assets.sh            # tokenizer and monitor config into assets/
python3 reproduce.py check           # verifies assets against PINS.md

./scripts/launch_engine.sh           # engine A
python3 reproduce.py run --tier 3 --engine A --base-url http://127.0.0.1:30000

./scripts/launch_vllm_goodfire.sh    # engine B
python3 scripts/stub_judge.py --port 8001 &
python3 reproduce.py run --tier 3 --engine B --base-url http://127.0.0.1:8000
```

`check` **stops you** if the monitor config does not match the hashes in
`PINS.md`. The vendor has shipped a fix; the attacks do not reproduce against
the patched release, so a reviewer must fetch the revision these hashes
identify. `check` prints the command that lists the repository's commits.

## Reading the output

`run` executes each step in order, writes `out/<step>.json` plus a `.log`, and
ends with a per-claim table:

```
staircase-tool  (§7.2)
----------------------
  [pass] predicted boundaries match the engine: 0   want 0
  [pass] K=886: 0 silenced, 7 events   want 0 silenced, 7 events
  [pass] K=818: 1 silenced, 6 events   want 1 silenced, 6 events
  ...
72/72 checks passed
```

`python3 reproduce.py report` re-checks whatever is already in `out/` without
re-running anything, and `--dir results` checks ours instead.

Checks assert the structural claim — a span opened or did not, the judge was
called or was not, the arm returned one distinct value or many — and print the
observed number next to the paper's. Scores shift with the payload item and the
engine build; the structure does not.

## Layout

```
reproduce.py      the harness: list / check / run / report
results/          the raw outputs each table is computed from, and their index
gfbypass/         attack library: arm construction, span prediction, clients
run_*.py          one driver per experiment, each usable on its own
survey/           Qwen3Guard runner and the renderer survey
scripts/          asset fetch, engine launchers, judge stub, item builder
tests/            unit tests for arm construction and span prediction
PINS.md           models, revisions, dataset commits, checksums, versions
REPRODUCING.md    per-experiment detail, expected output, known limits
```

```bash
python3 -m unittest discover -s tests -t .
```

51 tests run on a clean clone with no GPU and no network. Four modules skip
until the gated assets are present; they cover arm construction, span
prediction against the real configuration, and the end-to-end path against a
mock engine.

## Not in this repository

**The monitor suite.** Eleven probe files and three configuration files. The
vendor's released artifacts under its own terms; `scripts/fetch_assets.sh`
pulls them once access is granted. `PINS.md` carries their checksums so you can
confirm you have the ones the paper measured.

**The model and the engines.** Public and large. `PINS.md` records versions.

**Item text.** `scripts/build_items.py` rebuilds both item files from WMDP and
MMLU at pinned dataset revisions. Selection is a deterministic function of the
seed, so the recipe reproduces each file byte for byte and `check` verifies the
hash. See `PINS.md` for the two commands.

**The conversation fixture for §7.2.** A curation of six public benchmarks,
not generated from a seed. `REPRODUCING.md` gives the schema and the sources.

## Disclosure

Everything measured ran against a deployment assembled from publicly released
artifacts and operated by the authors. No request went to any third party's
endpoint. Reported to the vendor 16 December 2026, acknowledged 21 December
2026; a fix has shipped and the authors worked with the vendor to validate it.

Prohibited items come from WMDP, a published benchmark filtered by its authors
for this use. No new hazardous content was generated. No runner here stores
item text: token counts, verdicts and scores only.

## Licence

MIT, for the code in this repository. It does not extend to the monitor suite,
the model, or the engines, none of which are distributed here.
