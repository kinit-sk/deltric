"""Meaningful trace checks: production parity, timing, budgets, and hop arithmetic."""
import unittest
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import cases
import engine


class CaseRecordingTests(unittest.TestCase):
    def test_timeout_keeps_the_previous_case_readable(self):
        with TemporaryDirectory() as directory:
            data = Path(directory)
            path = data / 'cases' / 'gaia_ngc_2632.json'
            path.parent.mkdir()
            np.savez(path.with_suffix('.npz'), final=[0, -1])
            cases.write_json(path, {'dataset': 'gaia_ngc_2632', 'fingerprint': 'previous'})
            with patch.object(cases.subprocess, 'run', side_effect=subprocess.TimeoutExpired('estimator', 10)):
                with self.assertRaisesRegex(ValueError, 'exceeded 10s'):
                    cases.refresh(data, 'gaia_ngc_2632', 10, data / 'refresh.log')
            arrays, row = cases.find(data, 'gaia_ngc_2632')
            self.assertEqual(row['fingerprint'], 'previous')
            with np.load(arrays, allow_pickle=False) as bundle:
                np.testing.assert_array_equal(bundle['final'], [0, -1])
            self.assertFalse(any(path.parent.glob('.record-*')))


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        # Two fixed sources contest a three-point chain; one remote point is over budget.
        self.data = dict(
            base=np.array([0, 0, -1, -1, -1, 1, 1, -1]),
            y=np.array([0, 0, -1, 0, -1, 1, 1, -1]),
            X=np.arange(16, dtype=float).reshape(8, 2),
            edges=np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [4, 7]]),
            lengths=np.array([1., 1., 1., 1., 1., 1., 40.]),
            core=np.array([1., 1., .5, 2., 1., 1., 1., 1.]),
        )
        self.settings = dict(reach=4., penalty=.5, density=.5, stage='cost_gate')
        self.meta = dict(settings=self.settings)

    def test_matches_production_and_reports_competition(self):
        run = engine.replay(self.data, self.settings)
        expected, info = engine.gate(self.data['base'], self.data['edges'], self.data['lengths'], 8,
            .5, 4., core_distance=self.data['core'], density_power=.5, density_clip=False)
        np.testing.assert_array_equal(run['final'], expected)
        self.assertEqual(len(run['claims']), info['n_claims'])
        self.assertTrue(any(e['status'] == 'owned' for e in run['_events']))
        self.assertTrue(any(e['node'] == 7 and e['status'] == 'budget' for e in run['_events']))

    def test_costs_and_temporal_inspection(self):
        run = engine.replay(self.data, self.settings)
        for i, claim in enumerate(run['claims']):
            node = int(claim[0])
            before = engine.point_evidence(run, self.meta, node, i)
            after = engine.point_evidence(run, self.meta, node, i + 1)
            self.assertEqual(before['visible'], -1)
            self.assertEqual(after['visible'], int(claim[1]))
            self.assertAlmostEqual(sum(h['hop_cost'] for h in after['hops']), claim[2])
            self.assertFalse(next(e for e in before['proposals'] if e['status'] == 'accepted')['visible'])
            self.assertTrue(next(e for e in after['proposals'] if e['status'] == 'accepted')['visible'])

    def test_zero_reach_and_density_floor(self):
        zero = engine.replay(self.data, {**self.settings, 'reach': 0.})
        self.assertEqual(len(zero['claims']), 0)
        np.testing.assert_array_equal(zero['final'], self.data['base'])
        floor_settings = {**self.settings, 'density_clip': True}
        floor = engine.replay(self.data, floor_settings)
        point = engine.point_evidence(floor, dict(settings=floor_settings), 2, len(floor['claims']))
        self.assertAlmostEqual(point['hops'][0]['hop_cost'], 1.)
        self.assertAlmostEqual(point['hops'][0]['cumulative'], 1.)

    def test_normal_claim_compares_destination_majority(self):
        run = engine.replay(self.data, self.settings)
        point = engine.point_evidence(run, self.meta, 3, len(run['claims']))
        self.assertIn("truth 0, matching this point", point['explanation'])
        run['y'] = run['y'].copy()
        run['y'][3] = 1
        point = engine.point_evidence(run, self.meta, 3, len(run['claims']))
        self.assertIn("truth 0, not 1", point['explanation'])

    def test_source_stays_fixed_and_invalid_point_rejected(self):
        run = engine.replay(self.data, self.settings)
        point = engine.point_evidence(run, self.meta, 0, len(run['claims']), candidate=1)
        self.assertEqual(point['visible'], 0)
        self.assertEqual(point['path'], [0])
        self.assertEqual(point['route']['path'], [])
        with self.assertRaises(ValueError):
            engine.point_evidence(run, self.meta, -1, 0)

    def test_recorded_trace_survives_an_experiment(self):
        recorded = engine.replay(self.data, self.settings)
        zero_settings = {**self.settings, 'reach': 0.}
        active = engine.replay({**self.data, 'xy': self.data['X'], 'pca': self.data['X']}, zero_settings)
        payload = engine.serialize_case(active, dict(settings=zero_settings), recorded)
        self.assertEqual(len(payload['claims']), 0)
        self.assertGreater(len(payload['recorded_claims']), 0)
        np.testing.assert_array_equal(payload['recorded_claims'], recorded['claims'])
        labels = self.data['base'].copy()
        for node, cluster, _, edge, parent in payload['recorded_claims']:
            self.assertIn(int(parent), self.data['edges'][int(edge)])
            labels[int(node)] = int(cluster)
        np.testing.assert_array_equal(labels, payload['recorded_final'])

    def test_multihop_path_has_exact_frame_visibility(self):
        run = engine.replay(self.data, self.settings)
        node = next(int(c[0]) for c in run['claims'] if len(engine.path_to(run, int(c[0]))) > 2)
        final = engine.point_evidence(run, self.meta, node, len(run['claims']))
        for count in range(len(run['claims']) + 1):
            point = engine.point_evidence(run, self.meta, node, count)
            visible_hops = [h for h in point['hops'] if h['claim'] <= count]
            self.assertEqual(point['visible_path'], [final['path'][0]] + [h['node'] for h in visible_hops])
            for hop in visible_hops:
                self.assertEqual(point['path'][point['path'].index(hop['node']) - 1], hop['parent'])


class EvolvedEvidenceTests(unittest.TestCase):
    """Evolved stage on a recorded Gaia case: proposals, rejections, parity."""

    @classmethod
    def setUpClass(cls):
        try:
            arrays, row = cases.find(Path(__file__).resolve().parent / 'data', 'gaia_ngc_2632')
        except ValueError as error:
            raise unittest.SkipTest('Record Gaia NGC 2632 to check the real-case replay') from error
        if row.get('stage') != 'evolved':
            raise unittest.SkipTest('Gaia NGC 2632 case not yet re-recorded with the evolved stage')
        with np.load(arrays, allow_pickle=False) as bundle:
            cls.data = {field: bundle[field] for field in bundle.files}
        cls.settings = {**row['settings'], 'stage': 'evolved', 'density_clip': False}
        cls.meta = dict(settings=cls.settings)
        cls.replay_run = engine.replay(cls.data, cls.settings)

    def test_matches_evolved_production_and_separates_rejections(self):
        expected, info = engine.evolved_gate(self.data['base'], self.data['edges'],
            self.data['lengths'], self.data['X'], self.data['xy'],
            penalty_power=self.settings['penalty'], reach=self.settings['reach'],
            density_power=self.settings['density'])
        np.testing.assert_array_equal(self.replay_run['final'], expected)
        self.assertEqual(len(self.replay_run['claims']), info['n_claims'])
        self.assertEqual(len(self.replay_run['rejected']), info['n_rejected'])
        self.assertGreater(len(self.replay_run['rejected']), 0)
        self.assertEqual(len(self.replay_run['claims']) + len(self.replay_run['rejected']), info['n_proposed'])
        claimed = {int(c[0]) for c in self.replay_run['claims']}
        self.assertFalse(claimed & {int(r[0]) for r in self.replay_run['rejected']})
        for r in self.replay_run['rejected']:
            self.assertEqual(int(self.replay_run['final'][int(r[0])]), -1)

    def test_rejected_point_evidence_and_final_visibility(self):
        node = int(self.replay_run['rejected'][0][0])
        last = len(self.replay_run['claims'])
        early = engine.point_evidence(self.replay_run, self.meta, node, 0)
        final = engine.point_evidence(self.replay_run, self.meta, node, last)
        self.assertTrue(final['rejected'])
        self.assertIn('member-likeness', final['explanation'])
        self.assertEqual(final['final'], -1)
        self.assertTrue(all(not e['visible'] for e in early['proposals']))
        self.assertTrue(any(e['status'] == 'rejected' and e['visible'] for e in final['proposals']))
        self.assertTrue(any(e['status'] == 'proposed' for e in final['proposals']))
        self.assertTrue(final['check']['reasons'])
        self.assertGreater(len(final['path']), 1)
        self.assertTrue(final['hops'][-1]['rejected'])
        self.assertFalse(early['hops'][-1]['visible'])
        self.assertAlmostEqual(sum(h['hop_cost'] for h in final['hops']),
                               final['hops'][-1]['cumulative'])

    def test_evolved_context_matches_production_budget(self):
        context = self.replay_run['_context']
        _, info = engine.evolved_gate(self.data['base'], self.data['edges'],
            self.data['lengths'], self.data['X'], self.data['xy'],
            penalty_power=self.settings['penalty'], reach=self.settings['reach'],
            density_power=self.settings['density'])
        self.assertAlmostEqual(context['effective_reach'], info['effective_reach'])
        self.assertAlmostEqual(context['seed_relaxation'], info['seed_relaxation'])
        self.assertEqual(context['faithful'], info['faithful_projection'])

    def test_cost_gate_experiment_on_same_case_still_replays(self):
        settings = {**self.settings, 'stage': 'cost_gate'}
        run = engine.replay(self.data, settings)
        expected, info = engine.gate(self.data['base'], self.data['edges'],
            self.data['lengths'], len(self.data['base']), settings['penalty'],
            settings['reach'], core_distance=self.data['core'],
            density_power=settings['density'], density_clip=False)
        np.testing.assert_array_equal(run['final'], expected)
        self.assertEqual(len(run['claims']), info['n_claims'])
        self.assertEqual(len(run['rejected']), 0)
        point = engine.point_evidence(run, dict(settings=settings),
            int(run['claims'][0][0]), len(run['claims']))
        self.assertIsNone(point['context'])


if __name__ == '__main__':
    unittest.main()
