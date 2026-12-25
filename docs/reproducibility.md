# Reproducibility

## Scope

This repository preserves the latest compatible archived evaluator,
path-independent settings, and aggregate result records. It does not
redistribute benchmark data, the Wikipedia/Elasticsearch corpus, model weights,
or frozen plan caches.

## Runtime services and inputs

You need:

- Python dependencies from `requirements.txt`;
- an OpenAI-compatible local completion endpoint for the frozen answer model;
- an Elasticsearch index built over the matching Wikipedia passage corpus;
- HotpotQA fullwiki development data or the 2WikiMultiHopQA development data;
- frozen SFT decomposer plan and resolved-plan JSONL caches.

The versions in `requirements.txt` are a currently verified compatibility set,
not a recovered historical lockfile from the April experiments.

The archived default identified a local Llama 3 8B answer-model directory, but
its exact weight revision/checksum was not preserved. Likewise, the exact
Wikipedia passage preprocessing and Elasticsearch snapshot recipe was not
recovered. A rerun therefore requires compatible user-supplied assets and may
not be numerically bit-exact even when the documented settings are matched.

Obtain HotpotQA from its
[official project page](https://hotpotqa.github.io/), where the dataset is
distributed under CC BY-SA 4.0. Obtain 2WikiMultiHopQA from its
[official repository](https://github.com/Alab-NII/2wikimultihop), which declares
Apache License 2.0. Model weights, DeepRAG assets, and benchmark files are not
redistributed here; obtain them separately and follow their upstream terms.

## Main evaluation

Set portable paths and endpoints in the environment, then run the baseline and
repair conditions separately:

```bash
export DATASET=hotpotqa
export TEST_PATH=/path/to/hotpot_dev_fullwiki_v1.json
export PLAN_CACHE=/path/to/hotpotqa_plans_decomp_sft.jsonl
export RESOLVED_PLAN_CACHE=/path/to/hotpotqa_resolved_decomp_sft.jsonl
export API_BASE=http://127.0.0.1:8001
export LLM_MODEL=llama3_base
export ES_HOST=http://127.0.0.1:9200
export ES_INDEX=wikipedia

METHOD=qbm25 scripts/reproduce_main.sh
METHOD=greedy scripts/reproduce_main.sh
METHOD=local scripts/reproduce_main.sh
```

Use `DATASET=2wiki` and the corresponding three input files for 2WikiMultiHopQA.
`MAX_N=0` evaluates the complete split; a positive value is useful for smoke
tests.

By default, a run writes the aggregate JSON and a small `.result.tsv` sidecar.
Per-question entries in that JSON and the `.details.txt` sidecar are written
only when `--save_details` is supplied; leave that flag off when storage is
constrained. Supplying `--audit_out` separately requests a per-question JSONL
audit.

## Budget interpretation

Both main conditions retain a final answer input budget of `K=5` documents.
“Same budget” in the paper refers to this final context size. Local repair can
issue extra retrieval queries, so it is not an equal retrieval-call or latency
budget comparison.

## Archived boundary

The release was curated from a checksum-verified backup. The large per-example
traces remain offline because they contain benchmark answers, retrieved text,
model outputs, and machine-specific paths. The aggregate JSON files are enough
to reconstruct every numeric entry in the submitted paper's result tables.

## Archived external-input checksums

These path-independent hashes identify the external files used by the archived
workflow. The files are not redistributed here.

| Input | Bytes | SHA-256 |
|---|---:|---|
| HotpotQA fullwiki dev | 47,454,698 | `2f1f3e594a3066a3084cc57950ca2713c24712adaad03af6ccce18d1846d5618` |
| 2WikiMultiHopQA dev | 55,934,464 | `48b9bdc69654dc580fda5f935a48b88cb89f11887587310af60d406c8d0111a6` |
| HotpotQA frozen plans | 3,780,084 | `497374df1bca4c6e0455c0e3152dc667e4212793b02e6b7eb92983d2deac3ecc` |
| HotpotQA resolved plans | 7,847,953 | `8b8b455e2aef61cf80f8c03e7dc7391f5672ffe7e5599a0de9be1f387e448f6c` |
| 2WikiMultiHopQA frozen plans | 6,521,592 | `a66921c39a9b12dec1804dc6e356f1217c2dac19afa95e712ac7ddd74dfab806` |
| 2WikiMultiHopQA resolved plans | 13,981,845 | `1bc003aa6f237eedc09a94ee41f3a2b292830ba6f8ae1a55c8ed2e2a4c7ccbc2` |
