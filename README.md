# NeSyPROM

Anonymous code release for double-blind review. It contains code only: no data, no
transcripts, no traces, no fitted models and no results. NeSyPROM is a research
prototype for PHQ-8 screening from clinical interview transcripts. It is not a
diagnostic tool.

## What NeSyPROM does

Input: an interview transcript. Output: for each of the eight PHQ-8 items a
probability distribution over the answer options 0-3, a distribution over the total
score, and the probability that the total is at least 10.

It runs in three stages, each with its own command line tool.

1. **Evidence reading** (`nesyprom.cli.read_interviews`). For every participant:
   - *PAG (provenance-aware grounding).* An LLM proposes candidate quotes for each
     PHQ-8 item. A deterministic verifier keeps only quotes that occur in the
     participant's own turns.
   - *ESP (evidence status rules).* Rules assign each item an evidence status and a
     compatible set of answer levels. Items with no informative quote are searched
     once more (recheck). Items with no current-window evidence are not read; they get
     an absence flag instead.
   - *Reader.* For the remaining items the LLM picks one answer option from the
     verified quotes. Its JSON reply holds a short reasoning field and `"option"`, the
     chosen level (0-3); with greedy decoding this is the stored reading of the item
     (`Draft.top` in the trace). The log-probabilities of the digit token that follows
     `"option":` (top-20 alternatives, renormalised over the valid digits) are stored
     as a probability vector over the four levels (`draft.probs`, `prob_method:
     logprob`). If the server returns no usable log-probabilities, a coarse fallback
     built from the reply's `plausible_options` is stored instead (`prob_method:
     verbal`). JPI consumes the chosen level and the absence flag, not this
     probability vector.

   The result is one trace per participant (`traces.jsonl`): quotes, statuses, readings
   and absence flags.
2. **JPI fit** (`nesyprom.cli.fit_jpi`). Joint Psychometric Inference links the
   questionnaire answers, the readings and the absence flags to one latent trait
   (graded response models plus an absence model). Parameters are fitted by MAP-EM on a
   61-point grid, using the training traces and the training participants' PHQ-8 item
   answers. Only this stage has trainable parameters.
3. **JPI prediction** (`nesyprom.cli.predict_jpi`). For a new participant only the
   chosen levels (readings) and absence flags from stage 1 are used (no labels). The tool outputs the
   item distributions and their medians, the distribution and lower median of the
   total, and P(total >= 10) with the decision "screen positive if P >= 0.5".

## Requirements

- Python >= 3.10. The code uses the standard library only; nothing needs to be
  installed with pip to run it. Run from the repository root with `PYTHONPATH=src`
  (as in the commands below) or install in editable mode with `pip install -e .`.
  A non-editable `pip install .` is not supported: the protocol and source configs are
  looked up relative to the source tree.
- For stage 1: a local OpenAI-compatible chat server that returns token
  log-probabilities, such as vLLM. The example scripts serve two models:
  `Qwen/Qwen3.5-9B` (bf16, thinking disabled) and `nvidia/Llama-3.1-8B-Instruct-FP8`
  (an FP8 checkpoint).
- GPU notes (generic). One GPU that can hold an 8-9B model plus the KV cache for 8
  parallel sequences of up to 32768 tokens; roughly 20 GB or more of GPU memory for
  Qwen3.5-9B in bf16. The FP8 Llama checkpoint needs a GPU and vLLM build with FP8
  support. Stages 2 and 3 and the tests need no GPU.

## Repository layout

```
README.md  DATA.txt  .gitignore  pyproject.toml
src/nesyprom/            package (readers, rules, JPI model, command line tools in cli/)
configs/protocols/       PHQ-8 specification
configs/sources/         transcript source profiles (the runs use daic_woz_local_question)
configs/runs/            run configs: daic_woz_qwen35_9b, daic_woz_llama31_8b,
                         e_daic_qwen35_9b, e_daic_llama31_8b
scripts/                 serve_vllm_qwen.sh, serve_vllm_llama.sh (example server commands)
tests/                   offline unit tests; tests/fixtures/ holds synthetic interviews
data/                    you create this: licensed data goes here (git-ignored)
results/  models/  predictions/    created by the commands below (git-ignored)
```

## Data

The corpora are not included. See `DATA.txt` for how to request them from USC ICT, the
expected folder layout under `data/`, and the files that are used.

## Serving the LLM

Start one server and leave it running in its own terminal. The run configs expect
`http://localhost:8000/v1` and the model names below.

```sh
bash scripts/serve_vllm_qwen.sh     # Qwen/Qwen3.5-9B
# or
bash scripts/serve_vllm_llama.sh    # nvidia/Llama-3.1-8B-Instruct-FP8
```

Both listen on port 8000, so run only one at a time. To use another port, set `PORT`
for the script and pass `--set llm.base_url=http://localhost:<PORT>/v1` to
`read_interviews` (the override replaces the `llm.base_url` of the run config; the
local-server check below still applies). Environment variables `HOST`, `PORT`,
`GPU_UTIL`, `MAX_LEN`, `MODEL_PATH` and `EXTRA_ARGS` adjust the deployment.
`GPU_UTIL` is the GPU memory share given to vLLM; its default (0.30) is deliberately
small, so raise it (for example `GPU_UTIL=0.85`) if the weights and KV cache do not
fit. Settings that matter for the results: `--max-logprobs 20` (needed for answer-token
log-probabilities), `--max-model-len 32768`, `--max-num-seqs 8`,
`--generation-config vllm`, `--seed 0`.

What the run configs in `configs/runs/` expect (the `llm` block, identical in the four
files except for the model and the cache file):

| | Qwen configs | Llama configs |
|---|---|---|
| `provider` | `local_openai` | `local_openai` |
| `base_url` | `http://localhost:8000/v1` | `http://localhost:8000/v1` |
| `model` (= served model name) | `Qwen/Qwen3.5-9B` | `nvidia/Llama-3.1-8B-Instruct-FP8` |
| `extra_body` | `chat_template_kwargs.enable_thinking=false` | none |
| `cache` | `results/cache/qwen35_9b.sqlite` | `results/cache/llama31_8b.sqlite` |

All four set `stream: true`, `max_concurrency: 8`, `max_retries: 5` and `workers: 8`.
Check the server:

```sh
curl -s http://localhost:8000/v1/models
```

## How to run

All commands run from the repository root with `PYTHONPATH=src`. Relative paths inside
the configs (data, cache) are resolved against the repository root; paths given on the
command line are relative to the current directory.

`read_interviews` options:

| Flag | Meaning |
|---|---|
| `--config CONFIG` | run config JSON (required) |
| `--split {train,dev,test}` | participant list and label file to read (required) |
| `--out OUT` | output directory (required) |
| `--workers N` | participants read in parallel (default: `workers` of the config, 8) |
| `--set KEY=VALUE` | override a config field, repeatable, value parsed as JSON when possible (for example `--set llm.max_concurrency=4`) |
| `--ids A,B,C` | only these participant ids (default: all ids of the split) |
| `--final` | required for the test split (a guard against accidental test-set reads); every access is appended to `<out>/test_access.jsonl` |
| `--no-resume` | overwrite `<out>/traces.jsonl` instead of skipping finished participants |

Reading is resumable: rerun the same command to continue into the same `--out`. A
resume is refused if the config or prompts changed (use `--no-resume` or a new `--out`).
If some participants fail, the tool exits with status 1; rerun it to retry them.

### DAIC-WOZ (Qwen3.5-9B shown)

Step 1, read train, dev and test (server running):

```sh
export PYTHONPATH=src
CFG=configs/runs/daic_woz_qwen35_9b.json
python3 -m nesyprom.cli.read_interviews --config $CFG --split train --out results/daic_woz_qwen35_9b/train
python3 -m nesyprom.cli.read_interviews --config $CFG --split dev   --out results/daic_woz_qwen35_9b/dev
python3 -m nesyprom.cli.read_interviews --config $CFG --split test  --out results/daic_woz_qwen35_9b/test --final
```

Step 2, fit JPI on the train traces and the train labels:

```sh
python3 -m nesyprom.cli.fit_jpi \
  --traces results/daic_woz_qwen35_9b/train/traces.jsonl \
  --labels data/daic_woz/labels/train_split_Depression_AVEC2017.csv \
  --out models/jpi_qwen35_9b.json
```

Optional flags and defaults: `--n-grid 61` (latent grid nodes), `--cutoff 10`
(screening cut-off on the total), `--max-iter 100` (EM iterations), `--tol 1e-4` (EM
convergence tolerance). The labels CSV needs `Participant_ID`, the eight `PHQ8_*` item
columns and `PHQ8_Score`; every participant in the traces must have a label row.

Step 3, predict dev and test (no labels are read):

```sh
mkdir -p predictions
for s in dev test; do
  python3 -m nesyprom.cli.predict_jpi --model models/jpi_qwen35_9b.json \
    --traces results/daic_woz_qwen35_9b/$s/traces.jsonl \
    --out predictions/daic_woz_qwen35_9b_$s.csv \
    --jsonl predictions/daic_woz_qwen35_9b_$s.jsonl
done
```

For the Llama backbone: start `scripts/serve_vllm_llama.sh` instead, use
`configs/runs/daic_woz_llama31_8b.json`, and write to `results/daic_woz_llama31_8b/...`,
`models/jpi_llama31_8b.json` and `predictions/daic_woz_llama31_8b_*`. Each backbone gets
its own JPI fit from its own train readings.

### E-DAIC transfer (no refit)

Read E-DAIC with the E-DAIC config of the same backbone, then predict with the JPI model
fitted on DAIC-WOZ train. E-DAIC is not used for fitting.

```sh
export PYTHONPATH=src
CFG=configs/runs/e_daic_qwen35_9b.json
python3 -m nesyprom.cli.read_interviews --config $CFG --split dev  --out results/e_daic_qwen35_9b/dev
python3 -m nesyprom.cli.read_interviews --config $CFG --split test --out results/e_daic_qwen35_9b/test --final
for s in dev test; do
  python3 -m nesyprom.cli.predict_jpi --model models/jpi_qwen35_9b.json \
    --traces results/e_daic_qwen35_9b/$s/traces.jsonl \
    --out predictions/e_daic_qwen35_9b_$s.csv \
    --jsonl predictions/e_daic_qwen35_9b_$s.jsonl
done
```

E-DAIC sessions 300-492 are the same sessions as DAIC-WOZ. The E-DAIC configs set
`exclude_overlap_with_daic: true`, so the loader drops these sessions (and logs a
warning) before reading; sessions 600 and above, run by an automated interviewer, are
read. For Llama use `configs/runs/e_daic_llama31_8b.json` and
`models/jpi_llama31_8b.json`.

This release implements the method only. Evaluation protocols are not included; for
example, an out-of-fold JPI for E-DAIC development participants who also belong to the
DAIC-WOZ training set would have to be built separately (with the default loader those
sessions, 300-492, are skipped).

## Outputs

- `DIR/traces.jsonl` (stage 1): one JSON object per participant with the verified
  quotes, evidence statuses, readings, absence flags and cost fields. Next to it,
  `DIR/traces.manifest.json` records the config and prompt hashes of the run, and for
  test-split runs `DIR/test_access.jsonl` logs each access. Traces contain verbatim
  participant text: treat them as licensed data and never share them. LLM replies are
  also cached in the sqlite file named by `llm.cache` (under `results/cache/`); the
  cache is licensed data too.
- `models/*.json` (stage 2): the fitted JPI parameters and fit settings (number of
  participants, grid, EM iterations, convergence flag). No transcripts.
- `predictions/*.csv` (stage 3), one row per participant, columns in this order:
  `participant_id`, `phq8_1_anhedonia`, `phq8_2_depressed`, `phq8_3_sleep`,
  `phq8_4_tired`, `phq8_5_appetite`, `phq8_6_failure`, `phq8_7_concentration`,
  `phq8_8_psychomotor`, `total`, `p_screen`, `screen`. The item columns are the lower
  medians (0-3) of the predicted item distributions. `total` is the lower median of the
  predicted total distribution (integer, 0-24). `p_screen` is P(total >= cutoff), written
  with 6 decimals. `screen` is 1 if `p_screen >= 0.5`, else 0.
- `predictions/*.jsonl` (optional `--jsonl`), one object per participant with the keys
  `participant_id`, `items` (item id to median), `total`, `p_screen`, `screen`,
  `estimated` (item id to true when no reading existed for that item), `item_probs`
  (item id to the four probabilities of options 0-3) and `total_probs` (25 probabilities
  for totals 0-24).

### Trace fields not used by JPI

Traces keep more than JPI needs. `fit_jpi` and `predict_jpi` read only, per item, the
chosen level (when the reader ran and succeeded) and the absence flag (evidence status
`ABSENT` or `OUT_OF_WINDOW`). The rest is reported but not used:

- The evidence status and compatible set are recorded per item. In the shipped JPI
  setting (one reading channel with parameters per item, no compatible-set constraint)
  they matter only through the read/absent decision, not in the likelihood.
- `plausible` and `plausible_method` (a per-item set of plausible levels), and the
  `gates` name in `config`, belong to a routing step that is not part of the method.
- `aggregate`: a naive total (and its binary and band labels) summed from the per-item
  `final_code` values. It is not the JPI total.
- The protocol also lists an unscored safety item (thoughts of death or self-harm). It
  is not part of the PHQ-8 total and has no reader call and no JPI channel. The
  extractor is still asked about it; verified quotes are stored under
  `safety.unscored_evidence`, and `safety.flag` is set when they support it. This is not
  a risk assessment.

### Failure handling

- If the evidence extractor's reply is not valid JSON for the required schema, the
  client asks once more with the error appended. If the second reply is also invalid,
  that call yields no candidate quotes and a `call_failed` entry is added to the
  trace's `rejections`. The affected items are then treated like items without
  evidence (status `ABSENT` unless another call found quotes), so an extractor failure
  can be told apart from a transcript without evidence only through `rejections`.
- A failed reader call is handled separately: the item's trace state is `failed`, it
  has no reading, and it does not set the absence flag.

## Tests

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -t .
```

The suite has 201 tests and runs offline in under a minute. It uses a scripted LLM and
synthetic, AI-written interviews (`tests/fixtures/`) only. It needs no GPU, no server
and no licensed data.

## Licence and data use

- The DAIC-WOZ and E-DAIC corpora are licensed by USC ICT for academic, non-profit use.
  Do not redistribute transcripts or anything derived from them (traces, caches).
- Never send DAIC-WOZ or E-DAIC transcripts to a hosted LLM API. Use a local server.
  The LLM client can also talk to hosted OpenAI-compatible providers, but the code
  refuses a hosted provider, or a base URL that is not local or private, for these two
  datasets unless an explicit override is set in the config. Do not set it.
- The outputs are research estimates of questionnaire answers, not clinical diagnoses.

## Reproducibility notes

- Decoding is greedy (temperature 0) and the seed is 0, both in the run configs and on
  the server. The prompts, rules and PHQ-8 specification are fixed; only JPI is fitted.
- The server batches up to 8 concurrent requests. Batching is not bit-exact, so a
  fresh run can differ slightly from an earlier one at the level of individual replies
  and log-probabilities. Re-running with the same cache file replays stored replies.
- The Qwen run uses bf16 with thinking disabled. The Llama run uses the FP8 checkpoint
  named above, so the Llama setting is quantised.

License: to be added.

Citation: to be added after review.
