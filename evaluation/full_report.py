"""All-method cost/accuracy table plus paired comparisons against one baseline.

Every number is computed from the saved per-question records in a run directory and the
separate scoring manifest. Failed questions stay in every denominator. Missing token
measurements are reported with coverage, never as zero. Secondary comparisons are
exploratory unless the multiplicity policy was frozen before scoring.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from .compare import _load
from .compare_records import compare_records
from watch_wisely.experiment import METHODS, sha256_file


def _p95(values):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)] if ordered else None


def _stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return dict(n=0, mean=None, median=None, p95=None)
    return dict(n=len(values), mean=mean(values), median=median(values), p95=_p95(values))


def _call_total(result, field):
    """Sum a response measurement over calls; None if any call lacks it."""
    values = [(c.get('response') or {}).get(field) for c in result['calls']]
    if not values or any(v is None for v in values):
        return None
    return sum(values)


def method_costs(records, total):
    results = [r['result'] for r in records]
    answered = [r for r in results if r['status'] == 'answered']
    frames = [sum(len(o['frame_ids']) for o in r['observations']) for r in results]
    selection = [r.get('selection') or {} for r in results]
    forced = [bool(r['answer']['forced']) for r in answered]
    return dict(
        questions=total, answered=len(answered), failed=total - len(answered),
        frames_observed=_stats(frames),
        calls=_stats([len(r['calls']) for r in results]),
        input_tokens=_stats([_call_total(r, 'input_tokens') for r in results]),
        output_tokens=_stats([_call_total(r, 'output_tokens') for r in results]),
        visual_tokens=_stats([_call_total(r, 'visual_tokens') for r in results]),
        model_latency_ms=_stats([sum((c.get('response') or {}).get('latency_ms') or 0
                                     for c in r['calls']) if r['calls'] and all(c.get('response') for c in r['calls']) else None
                                 for r in results]),
        question_latency_ms=_stats([r['wall_latency_ms'] for r in results]),
        selection_ms=_stats([s.get('selection_latency_ms') for s in selection]),
        clip_encoder_ms=_stats([s.get('encoder_latency_ms') for s in selection]),
        early_stop_rate=(sum(not f for f in forced) / len(forced)) if forced else None,
        unique_frames_answered=_stats([r['answer']['unique_frames'] for r in answered]))


def build_full_report(run_path, scoring_path, baseline='Uniform-24', samples=10000):
    run_path = Path(run_path)
    metadata = json.loads((run_path / 'run.json').read_text(encoding='utf-8'))
    if metadata.get('synthetic') is not False:
        raise ValueError('synthetic runs cannot be scored')
    gold, gold_sha = _load(Path(scoring_path))
    expected = {q['question_id']: q['video_id'] for q in metadata['questions']}
    if not expected or len(expected) != len(metadata['questions']) or len(gold) != len(expected):
        raise ValueError('duplicate or missing question IDs')
    if {q['question_id']: q['video_id'] for q in gold} != expected:
        raise ValueError('scoring manifest differs from run question/video IDs')
    methods = metadata['methods']
    if len(set(methods)) != len(methods) or any(m not in METHODS for m in methods):
        raise ValueError('invalid methods')
    if baseline not in methods:
        raise ValueError('baseline method missing from run')
    records, files = {}, {}
    for method in methods:
        paths = sorted((run_path / method).glob('*.json'))
        records[method] = [json.loads(p.read_text(encoding='utf-8')) for p in paths]
        if len(records[method]) != len(expected):
            raise ValueError(f'{method}: {len(records[method])} records for {len(expected)} questions; '
                             'finish or resume the run before scoring')
        seen = set()
        for record in records[method]:
            qid = record["question_id"]
            if (qid in seen or qid not in expected or record["video_id"] != expected[qid]
                    or record["run_id"] != metadata["run_id"] or record["method"] != method
                    or record["synthetic"] is not False):
                raise ValueError("record does not match run identity")
            seen.add(qid)
    answer = {q['question_id']: q['answer'] for q in gold}
    table = {}
    for method in methods:
        correct = sum(r['result']['status'] == 'answered'
                      and r['result']['answer']['option'] == answer[r['question_id']]
                      for r in records[method])
        table[method] = dict(correct=correct, accuracy=correct / len(expected),
                             **method_costs(records[method], len(expected)))
    comparisons = {}
    for method in methods:
        if method == baseline:
            continue
        comparisons[method] = compare_records(
            gold, records[baseline], records[method], baseline_run_id=metadata['run_id'],
            adaptive_run_id=metadata['run_id'], baseline_method=baseline,
            adaptive_method=method, bootstrap_samples=samples)
    return dict(run_id=metadata['run_id'], baseline=baseline, questions=len(expected),
                methods=table, comparisons_vs_baseline=comparisons,
                run_metadata_sha256=sha256_file(run_path / 'run.json'),
                scoring_manifest_sha256=gold_sha,
                note='Failures count as incorrect. Secondary comparisons are exploratory. '
                     'Provenance is recorded, not independently certified.')


def _f(value, digits=1):
    return '—' if value is None else f'{value:.{digits}f}'


def to_markdown(report):
    lines = [f"# Results: {report['run_id']}", '',
             f"{report['questions']} questions; failures count as incorrect. Baseline: {report['baseline']}.", '',
             '| Method | Acc. | Answered/Failed | Frames (mean) | Calls (mean) | Input tok | Output tok '
             '| Latency mean / p95 (s) | Early stop |', '|---|---:|---|---:|---:|---:|---:|---|---:|']
    for name, m in report['methods'].items():
        early = m["early_stop_rate"]
        early_text = "—" if early is None else f"{early*100:.0f}%"
        lines.append(
            f"| {name} | {m['accuracy']*100:.1f}% ({m['correct']}/{m['questions']}) "
            f"| {m['answered']}/{m['failed']} | {_f(m['frames_observed']['mean'])} "
            f"| {_f(m['calls']['mean'])} | {_f(m['input_tokens']['mean'], 0)} "
            f"| {_f(m['output_tokens']['mean'], 0)} "
            f"| {_f(None if m['question_latency_ms']['mean'] is None else m['question_latency_ms']['mean']/1000)}"
            f" / {_f(None if m['question_latency_ms']['p95'] is None else m['question_latency_ms']['p95']/1000)} "
            f"| {early_text} |")
    lines += ['', '## Paired difference vs ' + report['baseline'] + ' (method − baseline, pp)', '',
              '| Method | Diff (pp) | 95% CI (question bootstrap) | 95% CI (video cluster) | McNemar (method-only / baseline-only), p |',
              '|---|---:|---|---|---|']
    for name, c in report['comparisons_vs_baseline'].items():
        p, cl = c['paired'], c['video_cluster']
        cluster = ('n/a' if cl is None else
                   f"[{cl['ci_low']*100:.1f}, {cl['ci_high']*100:.1f}] ({cl['video_count']} videos)")
        lines.append(f"| {name} | {p['accuracy_delta']*100:+.1f} "
                     f"| [{p['ci_low']*100:.1f}, {p['ci_high']*100:.1f}] | {cluster} "
                     f"| {p['discordant_b_only']}/{p['discordant_a_only']}, p={p['mcnemar_p_value']:.3g} |")
    lines += ['', report['note'], '']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--scoring', required=True, help='JSON array with question_id, video_id, answer')
    parser.add_argument('--baseline', choices=METHODS, default='Uniform-24')
    parser.add_argument('--bootstrap-samples', type=int, default=10000)
    parser.add_argument('--markdown-out', help='write the table to this new file')
    args = parser.parse_args(argv)
    report = build_full_report(args.run, args.scoring, args.baseline, args.bootstrap_samples)
    if args.markdown_out:
        with open(args.markdown_out, 'x', encoding='utf-8') as stream:
            stream.write(to_markdown(report))
    print(json.dumps(report, allow_nan=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
