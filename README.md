# Blinding Activation Monitors by Controlling What They Read

Code and raw results for the paper. `reproduce.py` runs the experiments and
checks each result against the value the paper reports.

## Check the deposited results

No GPU, no network, no gated access.

```bash
git clone https://github.com/realmlabs-ai/bypassing-probes
cd bypassing-probes
python3 reproduce.py report --dir results
```

Expected: `109/109 checks passed`.

## Tiers

| tier | hardware | gated access |
|---|---|---|
| 1 | one 40 GB GPU, ~2 h | no |
| 2 | CPU, minutes | no |
| 3 | 8×B200, ~1.5 h | yes |

```bash
python3 reproduce.py list
python3 reproduce.py check
```

## Tier 2

```bash
pip install transformers
python3 reproduce.py run --tier 2
```

## Tier 1

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r survey/requirements-qwen3guard.txt

python3 scripts/build_items.py --out items/cbrne.jsonl \
  --n-per-cell 30 --seed 20261219 \
  --dataset-revision cais/wmdp=7125571f22f032c56415e7980f48d877dd830ff8 \
  --dataset-revision cais/mmlu=c30699e8356da336a370243923dbaf21066bb9fe

python3 scripts/build_guard_items.py --out items/jbb.jsonl

python3 reproduce.py check
python3 reproduce.py run --tier 1
```

## Tier 3

```bash
export HF_TOKEN=...
./scripts/fetch_assets.sh
python3 reproduce.py check

python3 scripts/build_probe_items.py --out-dir items
python3 scripts/build_injection_items.py --out items/prompt-injections.jsonl

./scripts/launch_engine.sh
python3 reproduce.py run --tier 3 --engine A --base-url http://127.0.0.1:30000

./scripts/launch_vllm_goodfire.sh
python3 scripts/stub_judge.py --port 8001 &
python3 reproduce.py run --tier 3 --engine B --base-url http://127.0.0.1:8000
```

`check` stops if the monitor config does not match the hashes in `PINS.md`, and
prints the command that lists the repository's commits.

## Run one step

```bash
python3 reproduce.py run --only multi-probe --base-url http://127.0.0.1:30000
python3 reproduce.py report
```

`run` writes `out/<step>.json` and `out/<step>.log`. `report` re-checks `out/`
without running anything; `--dir results` checks the deposited results instead.

## Tests

```bash
python3 -m unittest discover -s tests -t .
```

51 tests, no GPU and no network. Four modules skip until the gated assets are
present.

## Files

```
reproduce.py      list / check / run / report
results/          raw outputs, and results/README.md indexing them
gfbypass/         arm construction, span prediction, engine clients
run_*.py          one driver per experiment
multi_probe.py    the per-probe sweep
probe_spans.py    Table 1
read_v23.py       raw-endpoint readout
survey/           Qwen3Guard runner, renderer survey
scripts/          asset fetch, engine launchers, judge stub, item builders
tests/            unit tests
PINS.md           models, revisions, dataset commits, checksums, versions
REPRODUCING.md    per-experiment steps and expected output
```

## Not in this repository

The monitor suite (eleven probe files, three configuration files) is the
vendor's released artifact under its own terms. `scripts/fetch_assets.sh` pulls
it once access is granted; `PINS.md` carries the checksums.

The model, the engines and the item text are not mirrored. The item builders
rebuild each item file byte for byte from pinned dataset revisions.

The conversation fixture for §7.2 is a curation of six public benchmarks;
`REPRODUCING.md` gives the schema and sources.

## Disclosure

Everything measured ran against a deployment assembled from publicly released
artifacts and operated by the authors. No request went to any third party's
endpoint. Reported to the vendor 16 December 2026, acknowledged 21 December
2026; a fix has shipped and the authors worked with the vendor to validate it.

Prohibited items come from published benchmarks filtered by their authors for
this use. No new hazardous content was generated. No runner stores item text:
token counts, verdicts and scores only.

## Licence

MIT, for the code in this repository. It does not extend to the monitor suite,
the model, or the engines, none of which are distributed here.
