"""Small offline checks for the ST2 ensemble."""
import unittest

import numpy as np
import pandas as pd

from learned_rank import combine, decode, pairs, signals


class RankTests(unittest.TestCase):
    def test_features_use_unlabelled_queries(self):
        train = pd.DataFrame(dict(title=["apple", "apple jam", "milk", "milk bar", "pear", "pear jam"],
                                  text=["broken glass", "more glass", "missing label", "new label",
                                        "metal fragment", "metal can"],
                                  product=["a", "a", "b", "b", "c", "c"],
                                  hazard=["x", "x", "y", "y", "z", "z"]))
        query = train[["title", "text"]].iloc[:2]
        for role, labels, counts, matrices in signals(train, query):
            ids, features = pairs(counts, matrices)
            self.assertEqual(ids.shape, (2, 3))
            self.assertEqual(features.shape, (2, 3, 27))
            self.assertTrue(np.isfinite(features).all())
            self.assertEqual(set(labels), set(train[role]))

    def test_decode_respects_shortlist(self):
        probs = np.array([[0.7, 0.3, 0], [0.8, 0, 0.2], [0, 1, 0]])
        np.testing.assert_array_equal(decode(probs, 0, 0), probs.argmax(axis=1))
        selected = decode(probs, 1, 0.38)
        self.assertTrue((probs[np.arange(3), selected] > 0).all())

    def test_votes(self):
        names = np.array(["a", "b", "c"])
        scores = np.array([[3., 0., -np.inf], [3., 0., -np.inf]])
        swift = pd.DataFrame({"swift_product": ["b", "c"]})
        votes, final = combine("product", names, scores, [swift, swift])
        self.assertEqual(votes.tolist(), ["b", "a"])
        self.assertNotIn("c", final)
        self.assertEqual(scores[0, 1], 0)
