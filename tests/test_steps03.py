"""Study 03 regression checks using the deposited measurements."""
from pathlib import Path
import unittest

import numpy as np

from movement_lab.gait03 import analyze, steps

ROOT = Path(__file__).resolve().parents[1] / 'results/03'


class StepTests(unittest.TestCase):
    def data(self, path):
        with np.load(ROOT / path) as record:
            return dict(record)

    def test_coasting_is_measurable_travel_without_steps(self):
        result = analyze(self.data('coast/slick-push.npz'), (.2, 0))
        self.assertGreater(result['along_m'], .19)
        self.assertTrue(result['complete'])
        self.assertEqual(result['steps'], [])
        self.assertFalse(result['bout'])

    def test_forward_steps_depend_on_support_and_actual_landing(self):
        record = self.data('initiation/forward-lag0.npz')
        events = steps(record)
        self.assertEqual([s['side'] for s in events], list('LR' * 9 + 'L'))
        # Truncate during the first observed swing. Its eventual landing is unavailable.
        short = {k:v[:260] for k,v in record.items()}
        self.assertEqual(steps(short), [])
        # Ablate all load observations to challenge the support requirement.
        record['load_bw'] = np.zeros_like(record['load_bw'])
        self.assertEqual(steps(record), [])

    def test_outcome_depends_on_direction_and_survival(self):
        record = self.data('initiation/forward-lag0.npz')
        self.assertTrue(analyze(record,(.2,0))['bout'])
        self.assertFalse(analyze(record,(-.2,0))['bout'])
        record['nonfoot'][-1] = True
        self.assertFalse(analyze(record,(.2,0))['bout'])
