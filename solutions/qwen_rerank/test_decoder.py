"""Small checks for decoder calibration. No Swift or model cache required."""
import unittest

import numpy as np
from sklearn.metrics import f1_score

from calibrate_decoder import grid, macro_scores, tune
from learned_rank import combine


class DecoderTests(unittest.TestCase):
    def test_grid_includes_default_and_argmax(self):
        names = np.array(["a", "b", "c"])
        logits = np.array([[1., 0., -np.inf], [0., 0.1, 0.2]])
        for role in ("product", "hazard"):
            options = list(grid(role))
            self.assertEqual(len({tuple(sorted(x.items())) for x in options}), 49)
            votes, default = combine(role, names, logits, [])
            np.testing.assert_array_equal(combine(role, names, logits, [], options[0])[1], default)
            np.testing.assert_array_equal(combine(role, names, logits, [], options[1])[1], votes)

    def test_label_union_per_setting(self):
        target = np.array([0, 0, 1, 5, 6])
        predictions = np.array([[0, 0, 1, 2, 3], [0, 0, 1, 0, 0], [1, 1, 0, 0, 1]])
        expected = [f1_score(target, p, average="macro") for p in predictions]
        np.testing.assert_allclose(macro_scores(target, predictions), expected)

    def test_only_calibration_labels_and_correct_hazards(self):
        truth = {"hazard": np.array([0, 0, 1, 1]), "product": np.array([1, 1, 0, 0])}
        preds = {"hazard": np.array([[1, 1, 1, 1], [0, 1, 0, 0]]),
                 "product": np.array([[0, 1, 0, 0], [1, 0, 1, 1]])}
        rows = np.array([0, 1])
        for _ in range(2):
            self.assertEqual(tune(truth, preds, rows), {"hazard": 1, "product": 1})
            for a in truth.values():
                a[2:] = 1 - a[2:]
