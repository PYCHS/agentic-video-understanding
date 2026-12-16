"""Video-MME annotations -> review sheets, kappa, frozen selection and run manifests.

Obtain Video-MME from its official distribution and follow its terms; nothing here
downloads or redistributes data. Gold answers never appear in review sheets or in the
inference manifest, only in the separate scoring manifest.

    python -m evaluation.videomme sheet  --annotations A --out sheet.csv
    python -m evaluation.videomme kappa  --a reviewer1.csv --b reviewer2.csv
    python -m evaluation.videomme freeze --annotations A --reconciled r.csv --seed 128 \
        --pilot-overlap forbid --out selection.json
    python -m evaluation.videomme build  --annotations A --selection selection.json \
        --videos-dir videos/ --out-dir data/manifests
"""
import argparse
import csv
import hashlib
import math
import json
import os
from pathlib import Path
import re

REVIEW_COLUMNS = ('question_id', 'video_id', 'duration_group', 'reviewer_id',
                  'silent_visual_answerable', 'brief_event_dependent',
                  'evidence_start_s', 'evidence_end_s', 'exclusion_reason')
LABELS = ('silent_visual_answerable', 'brief_event_dependent')
_TRUE, _FALSE = {'yes', 'true', '1', 'y'}, {'no', 'false', '0', 'n'}


def _options(raw):
    if isinstance(raw, str):
        raw = json.loads(raw)
    if isinstance(raw, dict):
        options = {str(k).strip().upper(): str(v).strip() for k, v in raw.items()}
    else:
        options = {}
        for item in list(raw):
            match = re.match(r'^\s*\(?([A-D])[\.\):]\s*(.*)$', str(item), re.S)
            if not match:
                raise ValueError(f'cannot parse option text: {item!r}')
            options[match.group(1)] = match.group(2).strip()
    if set(options) != set('ABCD'):
        raise ValueError('every question needs exactly options A-D')
    return {k: options[k] for k in 'ABCD'}


def load_annotations(path):
    """Normalised rows: question_id, video_id, video_file_id, duration_group, question, options, answer."""
    path = Path(path)
    if path.suffix == '.parquet':
        import pyarrow.parquet as pq
        rows = pq.read_table(path).to_pylist()
    elif path.suffix == '.csv':
        rows = list(csv.DictReader(path.open(encoding='utf-8', newline='')))
    elif path.suffix == '.jsonl':
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    else:
        rows = json.loads(path.read_text(encoding='utf-8'))
    out, seen = [], set()
    for row in rows:
        qid = str(row['question_id']).strip()
        if qid in seen:
            raise ValueError(f'duplicate question_id {qid}')
        seen.add(qid)
        answer = str(row.get('answer', '')).strip().upper()
        if answer not in ('A', 'B', 'C', 'D'):
            raise ValueError(f'{qid}: answer must be A-D')
        group = str(row.get('duration', row.get('duration_group', ''))).strip().lower()
        out.append(dict(question_id=qid, video_id=str(row['video_id']).strip(),
                        video_file_id=str(row.get('videoID', row['video_id'])).strip(),
                        duration_group=group, question=str(row['question']).strip(),
                        options=_options(row['options']), answer=answer))
    if not out:
        raise ValueError('no annotations')
    return out


def make_sheet(annotations, path, groups=('medium', 'long')):
    rows = [a for a in annotations if a['duration_group'] in groups]
    with open(path, 'x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, (*REVIEW_COLUMNS, 'question', 'options'))
        writer.writeheader()
        for a in rows:
            writer.writerow(dict(question_id=a['question_id'], video_id=a['video_id'],
                duration_group=a['duration_group'], question=a['question'],
                options=' | '.join(f'{k}. {v}' for k, v in a['options'].items())))
    return len(rows)


def _flag(value, column, qid):
    text = (value or '').strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError(f'{qid}: {column} must be yes/no (got {value!r}); unreviewed rows are not allowed')


def read_reviews(path):
    reviews = {}
    with open(path, encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        qid = row['question_id'].strip()
        if not qid or qid in reviews:
            raise ValueError(f'empty or duplicate review row for {qid}')
        visual = _flag(row['silent_visual_answerable'], 'silent_visual_answerable', qid)
        brief = _flag(row['brief_event_dependent'], 'brief_event_dependent', qid) if visual else None
        start, end = (float(row[k]) if (row.get(k) or '').strip() else None
                      for k in ('evidence_start_s', 'evidence_end_s'))
        if (start is None) != (end is None) or (start is not None and not (0 <= start < end < math.inf)):
            raise ValueError(f'{qid}: invalid evidence interval')
        if brief and (start is None or end - start > 10):
            raise ValueError(f'{qid}: brief events need a positive evidence interval of at most 10 s')
        reviews[qid] = dict(
            video_id=row['video_id'].strip(), duration_group=row['duration_group'].strip().lower(),
            reviewer_id=(row.get('reviewer_id') or '').strip(),
            silent_visual_answerable=visual, brief_event_dependent=brief,
            evidence_start_s=start, evidence_end_s=end,
            exclusion_reason=(row.get('exclusion_reason') or '').strip())
    return reviews


def cohen_kappa(a, b):
    """Binary kappa; None (with counts) when chance agreement is 1 and kappa is undefined."""
    if len(a) != len(b) or not a:
        raise ValueError('need equal, nonempty label lists')
    n = len(a)
    counts = dict(yes_yes=sum(x and y for x, y in zip(a, b)), yes_no=sum(x and not y for x, y in zip(a, b)),
                  no_yes=sum(not x and y for x, y in zip(a, b)), no_no=sum(not x and not y for x, y in zip(a, b)))
    po = (counts['yes_yes'] + counts['no_no']) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = None if pe == 1 else (po - pe) / (1 - pe)
    return dict(n=n, observed_agreement=po, chance_agreement=pe, kappa=kappa, counts=counts)


def kappa_report(path_a, path_b):
    a, b = read_reviews(path_a), read_reviews(path_b)
    common = sorted(set(a) & set(b))
    if set(a) != set(b):
        raise ValueError(f'reviewers rated different questions ({len(set(a)^set(b))} differ)')
    ids = [{r["reviewer_id"] for r in table.values()} for table in (a, b)]
    if any(len(group) != 1 or "" in group for group in ids) or ids[0] == ids[1]:
        raise ValueError("expected one distinct reviewer ID per sheet")
    if any(a[q][k] != b[q][k] for q in common for k in ("video_id", "duration_group")):
        raise ValueError("reviewers disagree on video identity or duration group")
    # Excluded questions carry no brief-event label. Counting them as joint
    # negatives would inflate agreement.
    both = [q for q in common if a[q][LABELS[0]] and b[q][LABELS[0]]]
    return {label: (cohen_kappa([a[q][label] for q in subset], [b[q][label] for q in subset])
                    if subset else {"n": 0, "kappa": None, "counts": {}})
            for label, subset in zip(LABELS, (common, both))}


def _rank(seed, qid):
    return hashlib.sha256(f'{seed}:{qid}'.encode()).hexdigest()


def freeze(annotations, reconciled_path, *, seed, pilot_overlap, per_group=50, pilot_size=20):
    """Outcome-blind selection: eligible questions ordered by sha256(seed:id), then capped per group."""
    if pilot_overlap not in ('allow', 'forbid'):
        raise ValueError('decide pilot overlap explicitly: allow or forbid')
    reviews = read_reviews(reconciled_path)
    known = {a['question_id']: a for a in annotations}
    unknown = sorted(set(reviews) - set(known))
    if unknown:
        raise ValueError(f'reviewed questions missing from annotations: {unknown[:3]}')
    eligible = {g: [] for g in ('medium', 'long')}
    exclusions = {}
    for qid, r in reviews.items():
        if known[qid]['video_id'] != r['video_id'] or known[qid]['duration_group'] != r['duration_group']:
            raise ValueError(f'{qid}: review sheet disagrees with annotations on video or duration')
        if r['silent_visual_answerable'] and not r['exclusion_reason'] and r['duration_group'] in eligible:
            eligible[r['duration_group']].append(qid)
        else:
            exclusions[qid] = r['exclusion_reason'] or 'not silent-visual answerable or outside medium/long'
    chosen, spare = [], []
    for group, ids in eligible.items():
        ids.sort(key=lambda q: _rank(seed, q))
        chosen += ids[:per_group]
        spare += ids[per_group:]
    chosen.sort(key=lambda q: _rank(seed, q))
    if pilot_overlap == 'allow':
        pilot = chosen[:pilot_size]
    else:
        pilot = sorted(spare, key=lambda q: _rank(seed, q))[:pilot_size]
    def entry(qid):
        r, a = reviews[qid], known[qid]
        return dict(question_id=qid, video_id=a['video_id'], duration_group=r['duration_group'],
                    brief_event_dependent=r['brief_event_dependent'],
                    evidence_start_s=r['evidence_start_s'], evidence_end_s=r['evidence_end_s'])
    return dict(schema_version=1, seed=seed, pilot_overlap=pilot_overlap, per_group_target=per_group,
                reconciled_sha256=hashlib.sha256(Path(reconciled_path).read_bytes()).hexdigest(),
                achieved={g: sum(reviews[q]['duration_group'] == g for q in chosen) for g in eligible},
                eligible_counts={g: len(v) for g, v in eligible.items()},
                questions=[entry(q) for q in chosen], pilot=[entry(q) for q in pilot],
                pilot_target=pilot_size, pilot_achieved=len(pilot),
                exclusions=dict(sorted(exclusions.items())))


def build_manifests(annotations, selection, videos_dir, out_dir, *, ext='.mp4', which='questions'):
    """Write questions.json (no gold) and scoring.json (gold) for the selected questions."""
    known = {a['question_id']: a for a in annotations}
    entries = selection['questions'] if which == 'questions' else selection['pilot']
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions, scoring = [], []
    for entry in entries:
        a = known[entry['question_id']]
        video = (Path(videos_dir) / f"{a['video_file_id']}{ext}").resolve(strict=True)
        questions.append(dict(question_id=a['question_id'], video_id=a['video_id'],
                              video_path=os.path.relpath(video, out_dir.resolve()),
                              question=a['question'], options=a['options']))
        scoring.append(dict(question_id=a['question_id'], video_id=a['video_id'], answer=a['answer']))
    suffix = '' if which == 'questions' else '_pilot'
    paths = []
    for name, rows in ((f'questions{suffix}.json', questions), (f'scoring{suffix}.json', scoring)):
        with open(out_dir / name, 'x', encoding='utf-8') as stream:
            stream.write(json.dumps(rows, indent=2, ensure_ascii=False) + '\n')
        paths.append(out_dir / name)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('sheet'); p.add_argument('--annotations', required=True); p.add_argument('--out', required=True)
    p = sub.add_parser('kappa'); p.add_argument('--a', required=True); p.add_argument('--b', required=True)
    p = sub.add_parser('freeze')
    p.add_argument('--annotations', required=True); p.add_argument('--reconciled', required=True)
    p.add_argument('--seed', type=int, default=128); p.add_argument('--out', required=True)
    p.add_argument('--pilot-overlap', choices=('allow', 'forbid'), required=True)
    p = sub.add_parser('build')
    p.add_argument('--annotations', required=True); p.add_argument('--selection', required=True)
    p.add_argument('--videos-dir', required=True); p.add_argument('--out-dir', required=True)
    p.add_argument('--ext', default='.mp4'); p.add_argument('--pilot', action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'sheet':
        print(make_sheet(load_annotations(args.annotations), args.out), 'rows written')
    elif args.command == 'kappa':
        print(json.dumps(kappa_report(args.a, args.b), indent=2))
    elif args.command == 'freeze':
        result = freeze(load_annotations(args.annotations), args.reconciled, seed=args.seed,
                        pilot_overlap=args.pilot_overlap)
        with open(args.out, 'x', encoding='utf-8') as stream:
            stream.write(json.dumps(result, indent=2) + '\n')
        print(json.dumps({k: result[k] for k in ('achieved', 'eligible_counts', 'pilot_achieved')}))
    else:
        selection = json.loads(Path(args.selection).read_text(encoding='utf-8'))
        for path in build_manifests(load_annotations(args.annotations), selection, args.videos_dir,
                                    args.out_dir, ext=args.ext, which='pilot' if args.pilot else 'questions'):
            print(path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
