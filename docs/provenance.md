# Provenance and release boundary

- Verified source archive SHA-256:
  `807b042d427ef24bc068701371a5284c6f98ac79d17cb32c451ca6e9a14584df`
- Latest compatible archived evaluator SHA-256 before portability edits:
  `2c0052939a94c5209c799c7c5ee89341cddf3587679e278169c93d5754c84414`
- Release edits: neutral module name and docstring; local model/index defaults
  replaced by runtime-friendly names; large per-question details sidecar made
  opt-in via `--save_details`; answer metrics independently rewritten from the
  official HotpotQA evaluator while preserving the archived behavior covered by
  the release tests.
- Submitted aggregate results: 14 JSON files, validated against the manuscript.
- Supplementary aggregate results: 10 post-submission JSON files, clearly
  separated from the submitted results.

The source backup ZIP itself, manifests containing local absolute paths, raw
datasets, model weights, caches, per-example traces, and logs are intentionally
outside this Git repository.

## Exact-reproduction caveat

ZIP timestamps place the full-development-set greedy and repair aggregates on
April 20, 2026, while the surviving hybrid evaluator is dated April 28, 2026.
The archive does not contain a separately frozen evaluator snapshot tied to the
April 20 commands. Code inspection and recorded settings indicate that this is
the latest compatible implementation, but they do not prove byte-for-byte code
identity with the original runs. Consequently:

- the aggregate JSON files are the authoritative submitted-result record;
- the evaluator is suitable for inspecting and rerunning the documented method;
- this repository does not claim bit-exact reproduction of the archived runs.

## Third-party code provenance

The answer normalization and single-reference EM/F1 semantics in
`src/evaluate_local_repair.py` are adapted from the
[official HotpotQA evaluator](https://github.com/hotpotqa/hotpot/blob/3635853403a8735609ee997664e1528f4480762a/hotpot_evaluate_v1.py),
distributed under the Apache License 2.0. The release implementation was
rewritten to support multiple reference answers, optional aliases, and mapping-
shaped metric outputs. The changes are identified in the source file and
`THIRD_PARTY_NOTICES.md`.

DeepRAG informed the decomposer-training-data provenance only. This repository
does not redistribute DeepRAG source code or model weights. The upstream
DeepRAG repository had no declared software license when reviewed on
2026-12-26, so no DeepRAG code is included in this release.
