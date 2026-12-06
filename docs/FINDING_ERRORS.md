# Stored CT-FineBench finding-error analysis

This module implements the ordered rules in the paper's Supplementary Section
S3.1. Decisions are computed from the finding name, extracted answer and candidate
report; there is no lookup of manually assigned labels by patient or question ID.
The 18 finding-specific pattern sets are in `saivr/finding_errors.py`.

For a single reference-positive finding-existence question, call the classifier
directly (synthetic example):

```python
from saivr.finding_errors import classify

decision = classify(
    resp="Answer: no",
    report="No pleural effusion.",
    finding="Pleural effusion",
)
assert decision["category"] == "false_negation"
```

For a complete evaluation, use `saivr-omission` with the input below; it filters
eligible questions and aggregates the decisions. Output `items.jsonl` records
the category, applied rule and matching report sentences for each item;
`summary.json` contains counts, rates and patient-cluster confidence intervals.
These output files are generated locally from the user's inputs, not bundled
patient-level evaluation data.

Input JSONL (synthetic example):

```json
{"id":"exam_A","patient_id":"patient_A","report":"No pleural effusion.","items":[{"question":["Pleural effusion","abnormal","Is pleural effusion found in the report?","yes"],"answer":{"value":"Answer: no"}}]}
```

The `question` four-tuple and `answer.value` are the saved CT-FineBench schema.
Only reference-positive `abnormal`/finding-existence questions enter the
analysis; attributes and reference-negative questions are excluded. This is
not RadBERT label extraction. Unsupported findings raise an error instead of
silently changing the denominator. Use the exact report text seen by extraction
(the paper removed anatomy-header strings before CT-FineBench).

Classification follows this priority exactly:

1. An extracted `yes` is recovered (`correct`), taking precedence over report rules.
2. Otherwise, both affirmative and negative report evidence yield `unclear`.
3. Affirmative evidence alone yields recovered (`correct`).
4. Negative or normality evidence alone yields `false_negation`.
5. No detected affirmative or negative evidence yields `omission`.

The `correct` output label denotes recovered finding presence, not correctness
of every finding attribute. CT-FineBench grades of 0, 0.5 and 1 are not used to
assign these categories. Every eligible positive question stays in the
denominator, including unclear cases. The missing-answer parser understands
`Answer: no answer` with explanatory text; an explicit `no` is not missing.

Summary rates are fractions (multiply by 100 for percentages). Confidence
intervals resample patients with replacement, retaining all their examinations
and questions, and recompute the pooled question-level rates. Default: 10,000
resamples, deterministic seed. These intervals do not quantify evaluator-model
or radiologist uncertainty. Do not reuse the chest-specific lexicon for AMOS;
its original analysis used a different evidence protocol stored in the private
archive. The CLI does not generate new questions, extract answers or grade CT-FB.

Obtain questions and reference answers from the
[official CT-FineBench release](https://huggingface.co/datasets/csyrf/CT-FineBench).
This is SAIVR's supplementary finding-error analysis, not an official
CT-FineBench annotation or replacement scoring protocol.
