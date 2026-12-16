# Preparing the proposed Video-MME study

The six-video feasibility check uses a convenience sample. Keep its scores
out of formal evaluation. Before examining any new predictions, use the
official annotations to prepare two independent human reviews.

```sh
python -m evaluation.videomme sheet --annotations data/annotations.parquet --out data/review.csv
python -m evaluation.videomme kappa --a data/reviewer-a.csv --b data/reviewer-b.csv
python -m evaluation.videomme freeze --annotations data/annotations.parquet \
  --reconciled data/reconciled.csv --seed 128 --pilot-overlap forbid --out data/selection.json
python -m evaluation.videomme build --annotations data/annotations.parquet \
  --selection data/selection.json --videos-dir data/videos --out-dir data/main
```

Use a blank copy of the sheet per reviewer, with one distinct reviewer ID
on each. Hide answer keys, model predictions and the other review. Mark
silent visual answerability first. For an answerable question, mark brief
dependence only when decisive evidence lies within one contiguous interval
of at most ten seconds. Record the interval and reasons for exclusions.
Never infer a person's review from a model prediction.

Agreement for answerability uses all joint ratings. Brief-event agreement
uses questions both reviewers judged visually answerable. Report both
denominators and counts. Kappa is undefined when chance agreement is one.
Reconcile disagreements only after computing agreement. Record the input
revision and hold out questions used to debug or tune the pipeline.
The example uses disjoint pilot IDs. Choose the overlap policy before
selection. Publish achieved sample counts, including any shortfalls.
