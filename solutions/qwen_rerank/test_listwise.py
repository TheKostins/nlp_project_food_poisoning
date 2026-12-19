"""Offline checks for listwise features and the optional neural ranker."""
import importlib.util
import unittest

import numpy as np


class FeatureTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "requires project environment")
    def test_bm25_groups_and_empty_matches(self):
        from listwise_data import bm25_features

        scores = np.array([[1., .6, .2], [0., 0., 0.]])
        top = np.array([[0, 1, 2], [0, 1, 2]])
        ids = np.array([[1, 0], [1, 0]])
        result = bm25_features([(scores, top)], np.array([0, 0, 1]), ids, 2)
        np.testing.assert_allclose(result[0], [[.2, -.8, .2], [1., 0., 1.6]])
        np.testing.assert_array_equal(result[1], 0.)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_candidate_permutation_and_text_gradient(self):
        import torch
        from listwise_train import Ranker

        torch.manual_seed(42)
        net = Ranker(27, 16, True).eval()
        x = torch.randn(2, 3, 27)
        docs, labels = torch.randint(1, 16, (2, 8)), torch.randint(1, 16, (5, 3))
        ids = torch.tensor([[2, 1, 0], [4, 3, 0]])
        logits = net(x, docs, labels, ids)
        perm = [2, 0, 1]
        torch.testing.assert_close(net(x[:, perm], docs, labels, ids[:, perm]), logits[:, perm])
        torch.nn.functional.cross_entropy(logits, torch.tensor([1, 2])).backward()
        for conv in net.text.conv:
            self.assertGreater(conv.weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
