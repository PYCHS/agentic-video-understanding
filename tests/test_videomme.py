import csv
import json
from pathlib import Path
import tempfile
import unittest

from evaluation.videomme import (build_manifests, cohen_kappa, freeze, kappa_report,
                                 load_annotations, make_sheet, read_reviews, REVIEW_COLUMNS)


def annotations(n=12):
    rows = []
    for i in range(n):
        rows.append(dict(video_id=f'{i//3:03d}', videoID=f'yt{i//3}', duration='medium' if i % 2 else 'long',
                         question_id=f'{i//3:03d}-{i%3+1}', question=f'Q{i}?',
                         options=[f'A. a{i}', f'B. b{i}', f'C. c{i}', f'D. d{i}'], answer='ABCD'[i % 4]))
    return rows


class VideoMmeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ann_path = self.root/'ann.json'
        self.ann_path.write_text(json.dumps(annotations()))
        self.ann = load_annotations(self.ann_path)

    def review(self, name, answerable):
        path = self.root/name
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, REVIEW_COLUMNS)
            writer.writeheader()
            for a in self.ann:
                ok = answerable(a)
                writer.writerow(dict(question_id=a['question_id'], video_id=a['video_id'],
                    duration_group=a['duration_group'], reviewer_id=name,
                    silent_visual_answerable='yes' if ok else 'no',
                    brief_event_dependent='yes' if ok and a['question'] == 'Q2?' else 'no',
                    evidence_start_s='10' if ok else '', evidence_end_s='15' if ok else '',
                    exclusion_reason='' if ok else 'needs audio'))
        return path

    def test_loading_and_sheet_hides_gold(self):
        self.assertEqual(self.ann[0]['options']['A'], 'a0')
        sheet = self.root/'sheet.csv'
        self.assertEqual(make_sheet(self.ann, sheet), 12)
        self.assertNotIn('answer', sheet.read_text().splitlines()[0].split(','))
        with self.assertRaises(FileExistsError):
            make_sheet(self.ann, sheet)

    def test_kappa_values_and_undefined_case(self):
        self.assertAlmostEqual(cohen_kappa([True, True, False, False], [True, False, False, False])['kappa'], 0.5)
        undefined = cohen_kappa([True, True], [True, True])
        self.assertIsNone(undefined['kappa'])
        self.assertEqual(undefined['counts']['yes_yes'], 2)
        a = self.review('a.csv', lambda x: True)
        b = self.review('b.csv', lambda x: x['question'] != 'Q0?')
        report = kappa_report(a, b)
        self.assertEqual(report['silent_visual_answerable']['n'], 12)

    def test_unreviewed_rows_rejected(self):
        path = self.review('r.csv', lambda x: True)
        text = path.read_text().replace('yes', '', 1)
        path.write_text(text)
        with self.assertRaisesRegex(ValueError, 'unreviewed'):
            read_reviews(path)

    def test_freeze_is_deterministic_outcome_blind_and_explicit(self):
        rec = self.review('rec.csv', lambda x: x['question'] not in ('Q0?', 'Q1?'))
        a = freeze(self.ann, rec, seed=128, pilot_overlap='allow', per_group=3, pilot_size=2)
        b = freeze(self.ann, rec, seed=128, pilot_overlap='allow', per_group=3, pilot_size=2)
        self.assertEqual(a, b)
        self.assertEqual(a['achieved'], {'medium': 3, 'long': 3})
        self.assertNotIn('Q0', json.dumps(a['questions']))
        self.assertEqual(len(a['exclusions']), 2)
        self.assertTrue(all(p in a['questions'] for p in a['pilot']))
        f = freeze(self.ann, rec, seed=128, pilot_overlap='forbid', per_group=3, pilot_size=2)
        ids = {q['question_id'] for q in f['questions']}
        self.assertTrue(ids.isdisjoint(p['question_id'] for p in f['pilot']))
        with self.assertRaises(ValueError):
            freeze(self.ann, rec, seed=128, pilot_overlap='maybe')
        self.assertEqual(freeze(self.ann, rec, seed=1, pilot_overlap='allow', per_group=3)['seed'], 1)

    def test_build_manifests_keep_gold_separate_and_load(self):
        rec = self.review('rec.csv', lambda x: True)
        selection = freeze(self.ann, rec, seed=128, pilot_overlap='allow', per_group=2, pilot_size=2)
        videos = self.root/'videos'
        videos.mkdir()
        for a in self.ann:
            (videos/f"{a['video_file_id']}.mp4").write_bytes(b'x')
        paths = build_manifests(self.ann, selection, videos, self.root/'manifests')
        questions = json.loads(paths[0].read_text())
        scoring = json.loads(paths[1].read_text())
        self.assertEqual(len(questions), 4)
        self.assertTrue(all('answer' not in q for q in questions))
        self.assertEqual({s['question_id'] for s in scoring}, {q['question_id'] for q in questions})
        from watch_wisely.experiment import load_questions
        self.assertEqual(len(load_questions(paths[0])), 4)
        with self.assertRaises(FileExistsError):
            build_manifests(self.ann, selection, videos, self.root/'manifests')
    def test_brief_kappa_uses_only_shared_visual_ratings(self):
        a = self.review('first', lambda _: True)
        b = self.review('second', lambda q: q['question'] != 'Q0?')
        result = kappa_report(a, b)
        self.assertEqual(result['brief_event_dependent']['n'], 11)
        with self.assertRaisesRegex(ValueError, 'distinct reviewer'):
            kappa_report(a, a)

    def test_invalid_interval_does_not_pass_screening(self):
        a = self.review('r', lambda _: True)
        data = a.read_text()
        for bad in ('10,21', '10,nan', '15,10', '10,'):
            a.write_text(data.replace('10,15', bad))
            with self.assertRaisesRegex(ValueError, 'interval'):
                read_reviews(a)
