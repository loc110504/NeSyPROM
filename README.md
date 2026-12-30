# NeSyPROM

Anonymous code release for double-blind review. It contains code only: no data, no
transcripts, no traces, no fitted models and no results. NeSyPROM is a research
prototype for PHQ-8 screening from clinical interview transcripts. It is not a
diagnostic tool.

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
