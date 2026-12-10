import unittest
import numpy as np
import pandas as pd
import torch

from depo.encoder import Encoder, training_profiles
from depo.inference import FrozenDirectionalEncoder, FrozenDEPO
from depo.classifier import fit_extra_trees
from depo.audit import score_bound, summarize_bin
from depo.openset_data import build_graphs, fit_scaler
from depo.rejector import calibrate, decide, fit_bank, knn_distance


class TestDEPO(unittest.TestCase):
    def test_frozen_mapping_and_cache(self):
        train = pd.DataFrame(dict(IPV4_SRC_ADDR=["a", "a", "b"], IPV4_DST_ADDR=["b", "a", "b"],
                                  x=[1., 2., 3.], Attack=["Benign", "Benign", "A"], row_id=[0, 1, 2]))
        q = pd.DataFrame(dict(IPV4_SRC_ADDR=["new", "a"], IPV4_DST_ADDR=["b", "other"],
                              x=[2., 3.], Attack=["A", "A"], row_id=[3, 4]))
        unk = q.assign(Attack="U")
        parts = dict(train=train, val_sel=q, val_thr=q, test_known=q, test_unknown=unk)
        scaler = fit_scaler(train, ["x"])
        graphs, meta = build_graphs(parts, scaler, ["x"], [-10., 10.])
        altered = dict(parts, test_known=q.assign(IPV4_SRC_ADDR="newer"))
        _, meta2 = build_graphs(altered, scaler, ["x"], [-10., 10.])
        self.assertEqual(meta["node_map"], {"a": 0, "b": 1})
        self.assertEqual(meta["fit_fingerprint"], meta2["fit_fingerprint"])
        self.assertEqual(graphs["test_known"]["edge_index"][0, 0].item(), meta["unseen_node"])
        model = Encoder(1, "depo", {"embedding_dim": 4}).eval()
        with torch.no_grad():
            model.fc_out.bias.fill_(0.2)
            model.fc_in.bias.fill_(0.3)
        context = training_profiles(graphs["train"])
        cache = FrozenDirectionalEncoder(model, context)
        edge, x = graphs["test_known"]["edge_index"], graphs["test_known"]["edge_attr"]
        full = model(*context[0], edge, x, context[1], False)
        z = cache.encode(edge[0], edge[1], x)
        torch.testing.assert_close(z, full)
        torch.testing.assert_close(z[0], cache.encode(edge[0, :1], edge[1, :1], x[:1])[0])
        bank = fit_bank(np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]], np.float32), "cpu")
        r = knn_distance(bank, z.numpy())[:, 0]
        np.testing.assert_allclose(r[0], knn_distance(bank, z[:1].numpy())[0, 0], atol=1e-5)
        with self.assertRaises(ValueError):
            knn_distance(bank, z.numpy(), (3,))

    def test_standalone_prediction(self):
        net = Encoder(2, "depo", {"embedding_dim": 4}).eval()
        mean_in = torch.tensor([[1., 2.], [0., 0.]])
        mean_out = torch.tensor([[2., 1.], [0., 0.]])
        cache = FrozenDirectionalEncoder(net, ((mean_in, mean_out), None))
        meta = dict(node_map={"a": 0}, unseen_node=1, features=["x", "y"],
                    scaler={"min": [0., 0.], "range": [1., 1.]}, clip=[-10., 10.],
                    classes=["Benign", "Attack"])
        src, dst = [0, 1, 0, 1], [0, 0, 1, 1]
        x = np.array([[1., 1.], [1., 2.], [3., 1.], [4., 4.]], np.float32)
        z = cache.encode(src, dst, x).numpy()
        forest = fit_extra_trees(z, [0, 0, 1, 1], 2, 1)
        bank = fit_bank(z, "cpu")
        state = FrozenDEPO(cache, meta, forest, bank, 1, 2.)
        names = ["a", "new", "a", "another"]
        dest = ["a", "a", "newer", "other"]
        labels, scores = state.predict_batch(names, dest, x)
        for i in range(len(x)):
            label, score = state.predict_one(names[i], dest[i], x[i])
            self.assertEqual(label, labels[i])
            self.assertAlmostEqual(score, scores[i], places=3)
        self.assertEqual(state.node_map, {"a": 0})
        rejected = FrozenDEPO(cache, meta, forest, bank, 1, -1.)
        self.assertEqual(rejected.predict_one("never-seen", "a", x[0])[0], 2)

    def test_score_bound(self):
        z = np.array([[1., 0.], [0., 0.]])
        other = np.array([[1., .1], [0., 0.]])
        d = np.linalg.norm(z-other, axis=1)
        b = score_bound(z, other, d)
        self.assertGreaterEqual(b[0], .1)
        self.assertEqual(b[1], 0.)
        self.assertEqual(summarize_bin(np.array([True, False]), delta=d)["n"], 1)

    def test_calibrate_predicted_groups(self):
        labels = np.repeat([0, 1], 100)
        pred = 1 - labels
        scores = np.r_[np.zeros(100), np.ones(100)]
        threshold = calibrate(scores, labels, 2, 0, .1, "per_class", predictions=pred)
        np.testing.assert_allclose(threshold["by_class"], [1., 0.])
        np.testing.assert_array_equal(decide(scores, pred, threshold, 2), pred)
        with self.assertRaises(ValueError):
            calibrate(scores, labels, 2, 0, .1, "per_class")


if __name__ == "__main__":
    unittest.main()
