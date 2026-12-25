# Third-party notices

## HotpotQA answer evaluator

The answer-normalization and single-reference answer-scoring semantics in
`src/evaluate_local_repair.py` are adapted from the
[official HotpotQA evaluator](https://github.com/hotpotqa/hotpot/blob/3635853403a8735609ee997664e1528f4480762a/hotpot_evaluate_v1.py).

HotpotQA code is licensed under the Apache License 2.0. The implementation in
this repository was rewritten and modified to support multiple gold answers,
optional aliases, and dictionary-shaped metric outputs.

