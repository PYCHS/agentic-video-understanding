"""Full report and failure analysis on a scripted run (test doubles, not model output)."""
import json
from pathlib import Path
import tempfile
import unittest

from evaluation.failure_analysis import analyse, load_intervals
from evaluation.full_report import build_full_report, to_markdown
from watch_wisely.backend import ModelResponse
from watch_wisely.experiment import execute, load_questions
from tests.test_experiment import Backend, Reader


class FixedAnswer(Backend):
    """Answers a chosen option; inspects once when allowed, like the scripted Backend."""
    def __init__(self, option, **kw):
        super().__init__(**kw)
        self.option = option
    def generate(self, messages):
        response = super().generate(messages)
        raw = json.loads(response.raw_text)
        raw['option'] = self.option
        return ModelResponse(json.dumps(raw), 100, 20, 40, 5)


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = self.root = Path(self.tmp.name)
        (root/'v.mp4').write_bytes(b'x')
        rows = [dict(question_id=f'q{i}', video_id=f'v{i%2}', video_path='v.mp4', question='Q?',
                     options=dict(zip('ABCD', 'abcd'))) for i in range(4)]
        (root/'questions.json').write_text(json.dumps(rows))
        gold = [dict(question_id=f'q{i}', video_id=f'v{i%2}', answer='AABB'[i]) for i in range(4)]
        (root/'gold.json').write_text(json.dumps(gold))
        questions = load_questions(root/'questions.json')
        # Uniform always says A (2/4 right); adaptive inspects then says B (2/4 right).
        execute(questions, FixedAnswer('A'), root/'u', run_id='r', methods=['Uniform-24'],
                provenance={}, reader_factory=Reader)
        self.run = root/'run'
        execute(questions, FixedAnswer('A'), self.run, run_id='r', methods=['Uniform-24'],
                provenance={}, reader_factory=Reader)

    def test_full_report_table_and_costs(self):
        # Add an adaptive method into a second run directory sharing identity.
        questions = load_questions(self.root/'questions.json')
        out = self.root/'both'
        execute(questions, FixedAnswer('B', inspect=True), out, run_id='b',
                methods=['Uniform-24', 'Adaptive-24'], provenance={}, reader_factory=Reader)
        report = build_full_report(out, self.root/'gold.json', samples=50)
        uni, ada = report['methods']['Uniform-24'], report['methods']['Adaptive-24']
        self.assertEqual((uni['questions'], uni['failed']), (4, 0))
        self.assertEqual(ada['calls']['mean'], 2)
        self.assertEqual(ada['frames_observed']['mean'], 16)
        self.assertEqual(ada['input_tokens']['mean'], 200)
        self.assertIsNotNone(uni['selection_ms']['mean'])
        self.assertIn('Adaptive-24', report['comparisons_vs_baseline'])
        text = to_markdown(report)
        self.assertIn('| Adaptive-24 |', text)
        # Incomplete run is refused.
        (out/'Adaptive-24'/'000003.json').unlink()
        with self.assertRaisesRegex(ValueError, 'finish or resume'):
            build_full_report(out, self.root/'gold.json', samples=50)

    def test_failure_analysis_categories(self):
        questions = load_questions(self.root/'questions.json')
        out = self.root/'fa'
        execute(questions, FixedAnswer('C', inspect=True), out, run_id='fa',
                methods=['Adaptive-24', 'Uniform-24'], provenance={}, reader_factory=Reader)
        intervals = self.root/'sel.json'
        intervals.write_text(json.dumps([
            dict(question_id='q0', evidence_start_s=31, evidence_end_s=36),   # survey frames at 22.5/37.5; inspect covers 0-30 only
            dict(question_id='q1', evidence_start_s=95, evidence_end_s=100),   # survey frame at 97.5
            ]))
        rows, summary = analyse(out, self.root/'gold.json', 'Adaptive-24',
                                load_intervals(intervals), versus='Uniform-24')
        by_id = {r['question_id']: r for r in rows}
        self.assertEqual(by_id['q0']['category'], 'missed_event')
        self.assertEqual(by_id['q1']['category'], 'observed_but_wrong')
        self.assertEqual(by_id['q2']['category'], 'wrong_unclassified')
        self.assertEqual(summary['intervals_available'], 2)
        self.assertEqual(summary['versus']['only_this_correct'], [])

    def test_failed_records_get_stage_category(self):
        questions = load_questions(self.root/'questions.json')
        out = self.root/'bad'
        execute(questions, Backend(invalid=True), out, run_id='bad', methods=['Uniform-24'],
                provenance={}, reader_factory=Reader)
        rows, summary = analyse(out, self.root/'gold.json', 'Uniform-24')
        self.assertEqual(summary['categories'], {'failed:decision:decision_rejected': 4})


def test_missing_response_has_unknown_model_latency():
    from evaluation.full_report import method_costs
    record = dict(result=dict(status='failed', calls=[dict(response=None)],
                               observations=[], wall_latency_ms=0.2))
    assert method_costs([record], 1)['model_latency_ms']['n'] == 0
