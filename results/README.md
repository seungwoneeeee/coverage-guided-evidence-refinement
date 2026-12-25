# Results

`raw/submitted/` contains the 14 small aggregate JSON files underlying the
submitted manuscript's Tables 2–5. The filenames were shortened and a final
newline was added during curation; the parsed JSON content matches the verified
archival source.

`raw/supplementary/` contains aggregate-only, post-submission controls on fixed
400-question subsets. They were not part of the submitted manuscript and must
not be presented as published results.

Run `python scripts/build_tables.py` to regenerate:

- `table2_selector.csv`: earlier b-lite selector comparison;
- `table3_answer.csv`: full-development-set answer results;
- `table4_5_evidence.csv`: full-development-set evidence diagnostics;
- `post_submission_controls.csv`: later 400-question control runs.

Large per-example audit JSONL, detailed outputs, and execution logs are retained
only in the offline archival ZIP and intentionally excluded from Git.

From the repository root, run `sha256sum -c results/raw/SHA256SUMS` to verify
all curated aggregate files. `raw/SOURCE_MAP.tsv` records the original ZIP
member corresponding to every shortened filename.
