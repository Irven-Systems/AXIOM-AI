# Offline Evaluation

KRIYA can score **already-produced** model outputs in local JSONL files. It does
not load a model or run inference. Each selected row must contain string values
for a prediction field and a reference field. Optional split filtering limits
scoring to rows whose split field equals the selected split value.

## Metrics

- **Exact match:** fraction of selected samples whose prediction exactly equals
  the reference, including case and whitespace.
- **Normalized exact match:** fraction equal after Unicode case folding and
  collapsing whitespace runs to one space.
- **Micro token precision/recall/F1:** whitespace-token multisets are compared
  case-insensitively across all samples; overlap counts repeated tokens.

Every report includes the valid sample count, skipped/invalid row counts,
bounded scan limits, selected fields and split, and a content SHA-256 when the
entire stable file was read. Raw prediction and reference strings are neither
returned nor persisted. A scan limit may produce partial metrics; reports label
the scan as partial and carry the truncation causes.

## Classification probability calibration

Use `kriya evaluation calibration ./data/classification.jsonl --bins 10`
to evaluate already-produced multiclass probability vectors. The same bounded
evaluator is available through `POST /api/evaluation/calibration` and the
Evaluation page. No classifier is loaded or executed.

Each JSONL row contains an example ID, the true class label, and a probability
object mapping every class to its predicted probability:

~~~json
{
  "example_id": "example-001",
  "label": "cat",
  "probabilities": {
    "cat": 0.82,
    "dog": 0.13,
    "bird": 0.05
  }
}
~~~

Every row must use the same 2–100 class labels. Probabilities must be finite
numbers in [0, 1] and sum to 1 within an absolute tolerance of 1e-6. Boolean,
non-finite, out-of-range, missing, duplicate-key, or inconsistent-class inputs
are rejected. Example IDs must be unique. The top-label prediction uses the
largest probability; exact ties resolve to the lexicographically smallest class
label so the result is deterministic. Configure 2–50 equal-width confidence
bins (default 10).

The report includes:

- **Multiclass Brier score:** mean over examples of the sum of squared
  probability errors against the one-hot true-class vector. This summed
  multiclass convention ranges from 0 to 2; lower is better.
- **Log loss:** mean negative natural log of the true-class probability. To
  keep the report finite, probabilities below 1e-15 are floored to 1e-15 for
  this calculation; the supplied vector is not modified.
- **Top-label expected calibration error (ECE):** confidence is the maximum
  class probability and accuracy is whether that class equals the true label.
  KRIYA computes the absolute confidence/accuracy gap in each equal-width bin,
  weighted by the fraction of examples in that bin. Empty bins have null
  summary values and contribute zero.
- **Accuracy:** fraction of examples whose top-probability class is correct.

ECE depends on the chosen number of bins and can hide class-specific
miscalibration; it is a compact top-label summary, not a complete calibration
diagnostic. Brier score and log loss also depend on the supplied class set and
the quality of the labels. Calibration metrics do not prove that a model is
reliable on a different population or deployment distribution.

Reports contain aggregate scores and per-bin counts/averages only. Example IDs,
class labels, true labels, and probability vectors are not returned or saved.
Input is scanned with bounded byte, row, line, and class limits; a truncated
scan is explicitly marked partial and describes only the examples observed.

## Retrieval and reranking evaluation

Use `kriya evaluation ranking ./data/ranking.jsonl --k 1 --k 3 --k 5 --k 10`
to score precomputed retrieval/reranking outputs. The same bounded evaluator is
available as `POST /api/evaluation/ranking` and in the Evaluation page. No model
is loaded and no retrieval request is executed during scoring.

Each JSONL row has three fields by default:

~~~json
{
  "query_id": "question-001",
  "ranked_document_ids": ["doc-17", "doc-03", "doc-22"],
  "relevance": {
    "doc-03": 3,
    "doc-17": 0,
    "doc-22": 1,
    "doc-91": 4
  }
}
~~~

The query ID must be unique within the scanned file. Ranked document IDs must be
unique within a query. The relevance mapping supplies integer grades from 0 to 4:
zero means non-relevant and four is the strongest relevance. Each query must have
at least one positive judgment. Unjudged retrieved documents—IDs missing from the relevance mapping—are
treated as non-relevant. Field names can be customised through the
CLI/API; the ordered ranking and relevance judgments must describe the same
query.

For each requested cutoff (k), KRIYA reports macro-averaged:

- **Recall@k:** relevant documents retrieved in the first (k), divided by all
  positively judged documents supplied for that query.
- **MRR@k:** reciprocal rank of the first positively judged result, or zero
  when none appears in the first (k).
- **MAP@k:** precision at each relevant retrieved rank, summed and divided by
  the total number of positively judged documents for that query.
- **nDCG@k:** discounted cumulative gain divided by ideal DCG, using gain
  (2^{grade}-1) and logarithmic rank discount.

Cutoffs must be unique, ascending integers from 1 to 100. Each query is limited
to 1,000 ranked IDs and 1,000 relevance judgments. The stream has byte, row and
line-size limits; a report labels a bounded scan as partial and applies metrics
only to the queries observed. Malformed rows, duplicate query IDs, duplicate
JSON keys, duplicate ranked IDs and invalid grades fail closed rather than
silently changing the metric population.

Reports contain query counts, cutoffs and aggregate metrics only. Query IDs,
document IDs and relevance labels are not returned or persisted. Metrics are
only as trustworthy as the supplied relevance judgments: unjudged documents
are treated as non-relevant, so incomplete judgments can understate retrieval
quality. Use representative, independently reviewed judgments before comparing
rankers or setting release thresholds.

## Deterministic bootstrap intervals

Each saved evaluation report includes 95% nonparametric percentile-bootstrap intervals
for exact match, normalized exact match, micro token precision, recall, and F1.
The evaluator draws 200 row-resamples with replacement and recomputes each metric
from the sampled row counts. Existing Wilson intervals for the two exact-match
rates remain available for continuity.

Memory use is bounded by deterministic reservoir samples: at most 2,048 rows for
the aggregate and 256 rows for each retained slice (at most 100 slices). Reports
include source-row and sampled-row counts, sample caps, a deterministic seed,
replicate count, method, and whether the scan covered the complete file or only
a bounded prefix. The seed is derived from the source content digest and selected
evaluation configuration. Re-running against the same stable file and options
reproduces the intervals. Reordering rows can change the bounded reservoir and
therefore the interval, even when aggregate point metrics remain unchanged.

Slice intervals are calculated only for groups that pass the configured minimum
disclosure threshold; suppressed groups expose neither identifiers nor intervals.
The reservoir stores metric counts only, never prediction/reference strings or
category labels. The sample cap means reported intervals may describe a
deterministic subset rather than every row in a large report or slice.

The bootstrap treats rows as independent and exchangeable within the reported
evaluation scope. Its intervals quantify resampling variability under that
assumption; they do not establish semantic quality, causal improvement, or
population representativeness. A bounded scan's intervals apply only to the
observed prefix and must not be presented as estimates for the whole file.

## Aggregate-only evaluation slices

An evaluation can optionally group aggregate metrics by one categorical JSONL
field. Use the CLI with `--slice-field cohort --max-slices 20 --min-slice-samples 5`,
or send `slice_field`, `max_slices`, and `min_slice_samples` to
`POST /api/evaluation/runs`. The maximum is bounded to 100 distinct groups
(default 20). The minimum disclosure threshold defaults to 5 valid samples
per group and is bounded to 10,000; choose a larger threshold for more
conservative cohort reporting. Set it to 1 only when disclosure of single-row
groups is appropriate for the dataset and operator. Supported category values are
strings up to 256 characters, integers, and booleans; null, arrays, objects,
floating-point values, and oversized strings are counted in
`slice_unavailable_rows` and do not enter a slice. These rows still contribute
to the overall metrics when their prediction and reference values are valid.

Reports contain only aggregate sample counts and exact-match/token metrics for
each group. The category value itself is not returned or persisted; the group
identifier is a SHA-256 digest over a type-tagged canonical value. To keep
memory bounded and avoid favouring early rows, KRIYA retains the groups with
the lowest opaque SHA-256 identifiers, independently of dataset row order.
Groups beyond the configured cap contribute to `slice_overflow_rows` and are
not included in the slice table. Groups that fit the cap but contain fewer
than the minimum valid samples are suppressed: neither their digest nor their
metrics are returned. The report includes only the number of suppressed groups
and rows, plus coverage counts for reported, suppressed, overflow, and
unavailable rows. `reported_row_coverage` is the fraction of all valid rows
represented by visible groups; `classified_row_coverage` also includes rows
from suppressed and overflow groups. Unavailable category rows are excluded
from both coverage numerators. The coverage object also identifies its
scope: `complete_file` only when the complete source was hashed without a scan
limit, otherwise `bounded_scan`. On a partial scan, `total_valid_rows` and
both coverage ratios apply only to valid rows observed in that bounded scan;
they must not be presented as whole-dataset coverage. These are coverage
diagnostics, not estimates of population representativeness.

**A hash is pseudonymization, not encryption.** Predictable or low-cardinality
categories can be recovered by guessing candidate values and comparing hashes.
Do not treat these identifiers as a safe way to disclose sensitive categories;
use non-sensitive category values or avoid slicing those fields. The report
never includes example rows or category labels.

## Baselines and regression gates

Create an immutable baseline report, then select it for a later run. Comparisons
are allowed when both reports use the same complete sample corpus and row
order. The comparison fingerprint covers every non-prediction field, including
the reference, split, prompt, and context, and excludes the selected prediction
field so model outputs can differ. KRIYA also stores a whole-output-file
SHA-256 for integrity; it includes predictions and will normally differ
between models. When prediction columns differ but both reports have the same
complete source-file SHA-256, KRIYA can still compare them because the source
snapshot itself is identical. The selected metric and allowed absolute score drop are stored
with the comparison result. A failed gate means the score dropped beyond that
threshold; it does not infer statistical significance or replace human review.
If a chosen baseline uses different examples or evaluation fields, KRIYA still
saves the new metrics and marks the comparison unavailable.

For example, create a baseline first, then pass its run ID when scoring the
candidate output:

```bash
kriya evaluation run ./data/baseline.jsonl --prediction-field prediction --reference-field reference --baseline
kriya evaluation run ./data/candidate.jsonl --prediction-field prediction --reference-field reference --baseline-run-id <baseline-run-id>
```

## Repeated saved-experiment comparisons

An offline evaluation can be linked to a saved, immutable training-plan snapshot.
The association records which plan the report is grouped under; it does not prove
that the plan was executed or that the saved model label is verified.

~~~bash
kriya evaluation run ./data/eval.jsonl \
  --prediction-field prediction --reference-field reference \
  --experiment-id <saved-experiment-id> --json

kriya evaluation compare-experiments <baseline-experiment-id> <candidate-experiment-id> \
  --metric token_f1_micro --json
~~~

The machine-readable comparison requires two distinct saved experiment IDs and
at least one complete linked offline evaluation per experiment. Every included
run must share the same full comparison-corpus SHA-256, reference field, split
configuration, slice field and minimum disclosure threshold, and sample count. Incomplete or partial reports are excluded and
counted. Scores are summarized by mean, sample standard deviation, minimum,
maximum, and contributing run IDs.

When each group has at least two complete replicates, KRIYA computes a
two-sided Welch unequal-variance t-test and reports its statistic, degrees of
freedom, and p-value. With fewer than two replicates in either group, the
comparison remains descriptive and the p-value is `null` with status
`insufficient_replicates`. If both groups have zero within-group variance,
the test statistic, degrees of freedom, and p-value are mathematically
undefined; KRIYA reports status `degenerate_zero_variance` and an explanatory
note instead of manufacturing a p-value. A single zero-variance group does
not by itself prevent computation when the other group has a non-zero
variance estimate. Treat the test as exploratory: it assumes independent
replicates, and it does not prove causal improvement, training execution, or
semantic quality. The comparison is read-only and does not run inference or
alter experiment snapshots.
## CLI

```bash
kriya evaluation run ./data/eval.jsonl \
  --prediction-field prediction --reference-field reference --split-field split \
  --split-value test --slice-field cohort --max-slices 20 --min-slice-samples 5 --baseline --json
kriya evaluation list --json
kriya evaluation show <run-id>
kriya evaluation delete <run-id>
```

Evaluation history is local in `.kriya/evaluations.json`, bounded to 1,000
records and 4 MB. Deleting a report never changes its dataset.

## MCP

Agents can call `kriya_evaluation_preflight` on JSONL files under the MCP
workspace's `data/` directory before preparing a saved evaluation. It uses the
same prediction/reference fields, optional split, and bounded scan limits as
`kriya_evaluation_run`. Both tools also accept optional `slice_field`, `max_slices` (default 20,
maximum 100), and `min_slice_samples` (default 5, maximum 10,000). Small groups
below the configured threshold are suppressed in both preflight and saved
reports; only aggregate suppression counts and coverage are returned. Preflight returns the slice
aggregates without saving; the run persists the same aggregate-only report.
Category values are never returned. Group IDs are SHA-256 pseudonyms, not
encrypted labels, and may be guessable for predictable categories. It returns
aggregate metrics, confidence intervals, sample counts, skipped-row counts,
and whether the scan reached the initial file size. Metrics use
`valid_samples`; rows excluded by the selected split are
intentional, while malformed JSON, non-object, overlong, missing-value, and
non-string rows require review. It returns no row values, paths, or content
hashes and saves no report. The scan checks device, inode, size, and modification
time before and after reading; those metadata checks do not bind a later run to
the same content. The run scans the current file again. Rerun preflight just
before seeking approval if the source may have changed; show changed results
and obtain approval again. `clear_for_user_approval` means no known scan or
data-quality blockers, not a model-quality judgment or approval.
`baseline_eligible` reflects complete-scan fingerprint criteria only; review
findings still apply.
Grant the preview permission separately:

```bash
kriya mcp allow kriya_evaluation_preflight
```

After showing the preflight results, get explicit approval before calling
`kriya_evaluation_run` to save aggregate metrics. That tool scores JSONL files
under the MCP workspace's `data/` directory after its permission is granted.
It uses bounded
64 MiB, 100,000-row, and 1 MiB-per-line limits and persists aggregate reports
only. Prediction/reference text is not returned or persisted. Local whole-file
and comparison fingerprints are persisted for integrity and baseline matching,
but MCP responses omit those hashes. Grant `kriya_evaluation_history`
separately to read saved run summaries or reports. Grant evaluation and history
separately:

```bash
kriya mcp allow kriya_evaluation_run
kriya mcp allow kriya_evaluation_history
```

Baseline marking is opt-in;
partial runs cannot be marked as baselines or produce a pass/fail comparison.
These metrics measure lexical overlap, not semantic quality. History lists are
bounded to 100 summaries per call. Set `baselines_only=true` to list only runs
explicitly marked as baselines; it returns every marked baseline and does not
select an active or latest baseline. This filter applies to history listings
and cannot be combined with `run_id`; comparisons still require an explicit
baseline run ID. `total` and `has_more` describe the filtered list. To continue,
pass the previous page's `next_cursor` value as
`after_run_id` and keep the same filter; the cursor anchors after that saved
run, so newly saved runs do not shift the continuation. Start a fresh first-page
request to include runs saved after paging began. If the cursor run was deleted
or aged out of retained history, start a fresh listing.

For example, request the first baseline page, then use that response's cursor
for the next page with the same filter:

```json
{"limit":20,"baselines_only":true}
{"limit":20,"baselines_only":true,"after_run_id":"<previous-next_cursor>"}
```

To compare saved runs after the fact, call `kriya_evaluation_compare` with a
marked baseline run ID, a current run ID, a metric (`exact_match`,
`normalized_exact_match`, or `token_f1_micro`), and a regression tolerance from
0 to 1. It returns baseline/current scores, the current-minus-baseline delta,
and `passed` or `regression` status. The tool uses the evaluation-history
permission, verifies the saved report manifests and saved corpus metadata, but
does not reopen source files or return row values. Corpus/configuration mismatch
returns `comparison_returned: false` with a reason code. Scores are lexical and
do not establish semantic quality or statistical significance.

For a user-requested diagnosis of a saved offline comparison,
`kriya_evaluation_compare_examples` accepts a baseline run ID, a current run
ID, and one transition category. `fixed`/`regressed` use raw exact match;
`token_f1_improved`/`token_f1_worsened` rank rows by the largest positive or
most negative per-row token-F1 delta and return the per-row baseline score,
candidate score, and delta. It also returns baseline/current corpus scores
(0–1), the current-minus-baseline delta, and saved tolerance status for the
selected regression metric across all `rows_compared` rows. These aggregate
values are separate from the returned examples. The current run must have been
saved against that baseline, and both reports must be complete and intact. The tool reopens the
reports' workspace-relative sources under `data/`, verifies their saved report
manifests and full content hashes, and confirms the comparison corpus before
returning examples. It returns exact-match transition counts and token-F1
change counts separately, plus up to three row numbers by default. Exact-match
examples use the first matching rows by default; set
`sample_strategy=uniform_hash` to select by deterministic SHA-256 priority
seeded with the baseline run ID, current run ID, and category, then list the
selected examples by row number. `sample_strategy` applies only to exact-match
categories; F1 categories always use metric ranking, so `uniform_hash` is
unavailable for them. At most three examples are illustrative, not
statistically representative. F1-ranked extremes are also intentionally not
representative. Per-row token-F1 deltas do not add up to the corpus-level
micro-F1 delta; the selected `token_f1_micro` score covers all compared rows.
Paired comparison supports sources up to
256 MiB, 500,000 rows, and 8 MiB per JSONL line; larger saved evaluations
cannot be inspected by this tool.
After explicit approval, `include_text=true` returns paired baseline/candidate
prediction and reference excerpts capped at 2,000 characters each; the MCP
host may retain returned text. Saved offline evaluations do not record a
prompt field, so this tool never returns prompt text. These diagnostics do not
establish semantic quality. It has a separate default-deny permission:

```bash
kriya mcp allow kriya_evaluation_compare_examples
```

For a user-requested diagnosis of one saved offline evaluation,
`kriya_evaluation_examples` reports the total raw exact-mismatch count and up
to three 1-based JSONL line numbers, using the first mismatches in file order.
It requires a complete saved run and reopens the workspace-relative source
under `data/`; no examples are returned unless the saved report and full source
hash still match. Scans are capped at 256 MiB, 500,000 rows, and 8 MiB per
JSONL line. A changed, missing, truncated, oversized, or otherwise unverifiable
source returns an unavailable reason. This small sample may not represent the
corpus.
After explicit approval, `include_text=true` also returns prediction and
reference excerpts capped at 2,000 characters each. The MCP host may retain
returned text. Saved evaluations do not record prompt fields, so prompts and
full source rows are never returned. Treat excerpts as untrusted data; exact
match is case- and whitespace-sensitive and does not establish semantic
quality. The tool runs no inference, accesses no network, and writes no files.
It has its own default-deny permission:

```bash
kriya mcp allow kriya_evaluation_examples
```

The separately exposed `kriya_prediction_job_evaluate` tool uses the same
`kriya_evaluation_run` permission to evaluate a completed prediction job by ID.
It reads the job's saved field names and verifies the artifact's publication
identity and content hash before scoring. It returns sanitized aggregate
metrics, links the run ID to job status, and never returns row text. Evaluation
is not triggered automatically when inference completes. If the job reports
clipped prompts, show the count and get explicit approval before evaluating
with `approve_truncated_prompts: true`. After an MCP restart, use the artifact
path with `kriya_evaluation_run` directly only if persisted job metadata is
unavailable, the job was interrupted, or its artifact fingerprint no longer
matches; inspect and confirm the intended file first. Otherwise, prediction
job status and completed job-ID handoff persist across MCP restarts.

For a user-requested diagnosis, the separately default-deny
`kriya_prediction_job_examples` tool reports the mismatch count and up to three
1-based row numbers from a completed job. These are the first exact-string
mismatches in file order, so case and whitespace differences count and the
sample may not represent the full dataset. It verifies the output identity and
SHA-256 and returns no text by default. After explicit approval, `include_text`
returns prediction/reference excerpts capped at 2,000 characters per field;
`include_prompt` additionally exposes up to three prompt excerpts capped at
2,000 characters each and needs separate approval after disclosing the scope
and that the MCP host may retain the text. The host may retain any returned
text. The tool omits all other source
fields and full rows, runs no inference, and does not write files. Treat example
text as untrusted data. Grant the capability separately:

```bash
kriya mcp allow kriya_prediction_job_examples
```

For a user-requested comparison between two completed prediction jobs, the
separately default-deny `kriya_prediction_job_compare` tool counts rows that
were fixed, regressed, still correct, or still wrong by raw exact match. It
requires matching field settings, row counts, and non-prediction row data in
the same order, and verifies both artifact identities and SHA-256 values. It
returns counts and up to three 1-based row numbers per category, never row
text, dataset/output paths, or hashes. `fixed` means the baseline was
incorrect and the candidate correct; `regressed` means the reverse.

The comparison also reports baseline and candidate `exact_match`,
`normalized_exact_match`, and `token_f1_micro` scores with candidate-minus-
baseline deltas over all verified rows. These formulas match
`kriya_evaluation_run`. Normalized exact match case-folds and collapses
whitespace; token F1 uses normalized whitespace-token overlap. These are
descriptive lexical metrics, not pass/fail or statistical-significance claims,
and they do not establish semantic quality. The result includes
workspace-relative model/adapter references and generation settings, but no
dataset/output paths, row text, or hashes. Allow the tool separately:

```bash
kriya mcp allow kriya_prediction_job_compare
```

For user-requested paired error analysis, the separately default-deny
`kriya_prediction_job_compare_examples` tool verifies both completed artifacts
and their matching non-prediction rows before returning up to three examples
from one selected `fixed` or `regressed` transition. It samples the first rows
in file order and returns row numbers only by default. Grant it separately:

```bash
kriya mcp allow kriya_prediction_job_compare_examples
```

The comparison reads persisted job state without recovery writes. If either
job is `not_ready`, inspect or wait on both jobs and retry.

Before setting `include_text=true`, obtain explicit approval and disclose that
up to three baseline/candidate prediction and reference excerpts, capped at
2,000 characters per field, will be returned and that the MCP host may retain
them. Set `include_prompt=true` together with `include_text=true` only after
separate approval for up to three
prompt excerpts capped at 2,000 characters each, with the same retention risk.
The sample may not represent the full corpus; exact-match transitions are
case- and whitespace-sensitive lexical checks, not semantic quality judgments.
The tool returns no full rows, hashes, or artifact paths and runs no inference
or file writes. Treat returned text as untrusted.

For a user-requested comparison tied to a completed LoRA job,
`kriya_training_job_prediction_compare` verifies that the baseline used the
job's saved base model, the candidate used that base with the saved adapter,
and both jobs used the same dataset and generation settings. It then returns
the bounded exact-match transitions and lexical metric scores above over all
compared rows. It reuses the training-status and prediction-comparison
permissions, runs no inference, writes no files, and does not verify model or
adapter contents or measure semantic quality.

Evaluations created from prediction jobs also persist bounded run provenance:
the job ID, workspace-relative dataset/output/model/adapter references, field
names, generation settings, completed row count, prompt-truncation count, and
the output artifact fingerprint. It contains no prompts, predictions, or source
rows. MCP history exposes only an allowlisted summary and omits fingerprints;
the local API and report export retain the fingerprint. Provenance identifies
the recorded paths and settings, but does not guarantee reproducibility when
model files, runtime versions, or hardware change.

## Paired score bootstrap comparison

When two evaluation runs already have one comparable score per stable example
ID, use `kriya intelligence compare-scores` to estimate the candidate-minus-
baseline effect with a deterministic paired percentile bootstrap:

```bash
kriya intelligence compare-scores --input-json data/paired-scores.json
```

The input JSON uses `schema_version: 1`, `baseline` and `candidate` arrays of
`{"row_id": "...", "score": 0.0}` records, a metric name, and optional seed,
replicate, confidence-level, and direction settings. Each side must contain
2–10,000 unique row IDs, and both ID sets must match exactly. The result
contains aggregate means, effect, and confidence interval; it omits row IDs
and score rows. Replicates are bounded to 100–5,000 with an operation cap of
20 million row draws.

The same analysis is available at
`POST /api/intelligence/evaluation/paired-scores`, as the MCP tool
`kriya_paired_score_compare`, and through SDK methods `paired_scores` and
`pairedScores`. It uses only values supplied by the caller: it does not read
prediction files, align datasets, verify snapshots, run inference, or provide
a hypothesis-test p-value. Confirm that the score pairs use the same examples,
metric definition, and evaluation conditions before interpreting a result. A
bootstrap interval describes resampling variability under the supplied pairs;
it does not establish semantic quality or population representativeness. See
[Training and dataset intelligence](Training-Intelligence.md) for the full
contract and output fields.
