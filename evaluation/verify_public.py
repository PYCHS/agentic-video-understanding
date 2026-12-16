"""Audit the published trace, including controller budgets, counts and paired statistics."""
import json
import math
from pathlib import Path
from statistics import mean

from .paired_stats import summarize_paired_results
from watch_wisely.experiment import sha256_file


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root):
    def read(name):
        return json.loads((root/name).read_text())
    report, meta = read("report.json"), read("run.json")
    rows, tokens = read("traces.json"), read("replayed.json")
    require(sha256_file(root/"run.json") == report["run_metadata_sha256"], "run metadata changed")
    ids = [q["question_id"] for q in meta["questions"]]
    require(ids == ["496-1", "647-1", "314-1", "634-1", "522-1", "673-1"], "subset changed")
    methods = ["Uniform-24", "Adaptive-24"]
    require(meta["methods"] == methods and meta["synthetic"] is False, "run type changed")
    expected = [(i, m) for i in ids for m in methods]
    for table in (rows, tokens):
        require([(r["question_id"], r["method"]) for r in table] == expected, "pairs incomplete")
    for row, record in zip(rows, tokens, strict=True):
        seen = set()
        counts = record["calls"]
        groups = row["frames_by_round_s"]
        require(len(groups) == len(counts) == len(row["calls"]) <= 4, "round mismatch")
        for i, (batch, call, cost) in enumerate(zip(groups, row["calls"], counts, strict=True)):
            want = (24 if row["method"] == methods[0] else 8) if i == 0 else row["calls"][i-1]["requested"]
            require(len(batch) == want and want in (4, 8, 24), "batch size")
            require(all(0 <= t < row["duration_s"] for t in batch), "bad timestamp")
            require(len(seen.union(batch)) == len(seen) + len(batch), "duplicate frame")
            seen.update(batch)
            require(len(seen) == call["images"] == cost["images"] <= 24, "image count")
            require(set(call.get("evidence_s", ())) <= seen, "unobserved citation")
            require(0 < cost["visual_tokens"] <= cost["input_tokens"], "invalid token count")
        require(len(seen) == row["unique"], "wrong unique total")
        require(sum(c["images"] for c in counts) == row["presented"], "wrong presentation total")
        require(row["status"] == "answered" or not row["correct"], "failure counted correct")
    outcomes = []
    for m in methods:
        subset = [r for r in rows if r["method"] == m]
        stats = report["methods"][m]
        outcomes.append([r["correct"] for r in subset])
        require(sum(outcomes[-1]) == stats["correct"], "accuracy mismatch")
        require(sum(r["status"] == "failed" for r in subset) == stats["failed"], "failure count")
        require(mean(r["unique"] for r in subset) == stats["frames_observed"]["mean"], "frame mean")
        require(mean(r["presented"] for r in subset) == stats["mean_image_presentations"], "image mean")
        require(mean(len(r["calls"]) for r in subset) == stats["calls"]["mean"], "call mean")
        require(math.isclose(mean(r["latency_s"] for r in subset),
                             stats["question_latency_ms"]["mean"]/1000, abs_tol=.00051), "time mean")
        lengths = [sum(c["input_tokens"] for c in r["calls"]) for r in tokens if r["method"] == m]
        require(mean(lengths) == stats["input_tokens"]["mean"], "input length mismatch")
    paired = summarize_paired_results(*outcomes, bootstrap_samples=10000, seed=128)
    require(vars(paired) == report["comparisons_vs_baseline"]["Adaptive-24"]["paired"], "paired stats")
    print("Verified six pairs, budgets, citations, prompt lengths and paired statistics.")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parents[1]/"docs/field-test/results")
