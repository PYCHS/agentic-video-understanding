"""Per-question error audit from saved records.

Primary category (one per question):
  correct | failed:<stage>:<last call status> | missed_event | observed_but_wrong | wrong_unclassified
`missed_event` / `observed_but_wrong` need a frozen evidence interval for the question
(from screening); without one a wrong answer is `wrong_unclassified`.
Flags (not exclusive): stopped_early, cited_outside_interval, inspected_wrong_place.
These are mechanical labels meant to focus manual review, not a verdict on why a
model erred. Gold answers are read here, never during inference.
"""
import argparse
import csv
import json
from pathlib import Path

FIELDS = ('question_id', 'video_id', 'method', 'category', 'option', 'gold', 'frames',
          'stopped_early', 'cited_outside_interval', 'inspected_wrong_place', 'error')


def _inspect_requests(result):
    requests = []
    for call in result['calls']:
        if call['status'] != 'accepted' or not call.get('response'):
            continue
        try:
            action = json.loads(call['response']['raw_text'])['action']
        except (ValueError, KeyError, TypeError):
            continue
        if isinstance(action, dict) and action.get('name') == 'inspect':
            requests.append((action['start'], action['end']))
    return requests


def classify(record, gold, interval=None):
    result = record['result']
    option = (result['answer'] or {}).get('option')
    row = dict(question_id=record['question_id'], video_id=record['video_id'],
               method=record['method'], option=option, gold=gold,
               frames=sum(len(o['frame_ids']) for o in result['observations']),
               stopped_early=False, cited_outside_interval=False,
               inspected_wrong_place=False, error=result.get('error'))
    if result['status'] == 'failed':
        last = result['calls'][-1]['status'] if result['calls'] else 'no_call'
        row['category'] = f"failed:{result['failed_stage']}:{last}"
        return row
    if option == gold:
        row['category'] = 'correct'
        return row
    row['stopped_early'] = not result['answer']['forced']
    if interval is None:
        row['category'] = 'wrong_unclassified'
        return row
    start, end = interval
    seen = [t for o in result['observations'] for t in o['actual_s']]
    inside = [t for t in seen if start <= t <= end]
    row['category'] = 'observed_but_wrong' if inside else 'missed_event'
    evidence = result['answer']['evidence']
    row['cited_outside_interval'] = bool(evidence) and not any(start <= t <= end for t in evidence)
    requests = _inspect_requests(result)
    row['inspected_wrong_place'] = bool(requests) and not any(a < end and b > start for a, b in requests)
    return row


def load_intervals(path):
    rows = json.loads(Path(path).read_text(encoding='utf-8'))
    intervals = {}
    for row in rows:
        start, end = row.get('evidence_start_s'), row.get('evidence_end_s')
        if start is None or end is None:
            continue
        if not 0 <= start <= end:
            raise ValueError(f"bad evidence interval for {row['question_id']}")
        intervals[row['question_id']] = (float(start), float(end))
    return intervals


def analyse(run_path, scoring_path, method, intervals=None, versus=None):
    run_path = Path(run_path)
    gold = {r['question_id']: r['answer']
            for r in json.loads(Path(scoring_path).read_text(encoding='utf-8'))}
    intervals = intervals or {}

    def records(name):
        out = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((run_path/name).glob('*.json'))]
        if {r['question_id'] for r in out} != set(gold):
            raise ValueError(f'{name}: records do not cover the scoring manifest exactly')
        return {r['question_id']: r for r in out}

    mine = records(method)
    rows = [classify(r, gold[q], intervals.get(q)) for q, r in mine.items()]
    counts = {}
    for row in rows:
        counts[row['category']] = counts.get(row['category'], 0) + 1
    summary = dict(method=method, questions=len(rows), categories=dict(sorted(counts.items())),
                   stopped_early=sum(r['stopped_early'] for r in rows),
                   cited_outside_interval=sum(r['cited_outside_interval'] for r in rows),
                   inspected_wrong_place=sum(r['inspected_wrong_place'] for r in rows),
                   intervals_available=sum(q in intervals for q in gold))
    if versus:
        other = records(versus)
        def ok(record, q):
            r = record['result']
            return r['status'] == 'answered' and r['answer']['option'] == gold[q]
        summary['versus'] = dict(method=versus,
            only_this_correct=sorted(q for q in gold if ok(mine[q], q) and not ok(other[q], q)),
            only_other_correct=sorted(q for q in gold if ok(other[q], q) and not ok(mine[q], q)))
    return rows, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--scoring', required=True)
    parser.add_argument('--method', required=True)
    parser.add_argument('--versus', help='another method for the discordant-question lists')
    parser.add_argument('--intervals', help='screening/selection JSON with evidence_start_s/evidence_end_s')
    parser.add_argument('--csv-out', help='new CSV file with one row per question')
    args = parser.parse_args(argv)
    rows, summary = analyse(args.run, args.scoring, args.method,
                            load_intervals(args.intervals) if args.intervals else None, args.versus)
    if args.csv_out:
        with open(args.csv_out, 'x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
