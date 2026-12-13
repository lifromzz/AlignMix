import contextlib
import io
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from alignmix import evaluate, train
from alignmix.augment import (Summary, candidate_pool, mix, neighbors, prototypes,
                              retrieve, sinkhorn)
from alignmix.comparisons import bag_transform, component_mix, mixup, slide_mix
from alignmix.data import Slide, load_bag, read_manifest
from alignmix.demo import create
from alignmix.metrics import metrics
from alignmix.models import MODELS
from alignmix.split import assign, write_manifest


class AlignMixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(3)

    def test_reverse_label_tracks_its_own_features(self):
        a = torch.tensor([[0.], [10.]])
        b = torch.tensor([[1.], [8.], [11.]])
        y, z = torch.eye(2)
        ab, ba, original = mix(a, b, y, z, 0.25, chunk=1)
        torch.testing.assert_close(ab[0].flatten(), torch.tensor([0.75, 10.75]))
        torch.testing.assert_close(ba[0].flatten(), torch.tensor([0.25, 9.5, 10.25]))
        torch.testing.assert_close(ab[1], torch.tensor([0.25, 0.75]))
        torch.testing.assert_close(ba[1], torch.tensor([0.75, 0.25]))
        self.assertIs(original[0], a)

    def test_tiled_search(self):
        a, b = torch.randn(17, 4), torch.randn(23, 4)
        for far in (True, False):
            ab, ba = neighbors(a, b, 6, far)
            distances = torch.cdist(a, b) * (-1 if far else 1)
            self.assertTrue(torch.equal(ab, distances.argmin(1)))
            self.assertTrue(torch.equal(ba, distances.argmin(0)))

    def test_sinkhorn_entropy_and_zero_mass(self):
        cost = torch.zeros(1, 2, 3)
        a = torch.tensor([[0.3, 0.7]])
        b = torch.tensor([[0.5, 0.0, 0.5]])
        score, plan, error = sinkhorn(cost, a, b)
        torch.testing.assert_close(plan, a[:, :, None] * b[:, None, :])
        self.assertLess(error.item(), 1e-6)
        self.assertAlmostEqual(score.item(), 0.5 * torch.xlogy(plan, plan).sum().item())
        self.assertEqual(sinkhorn(cost, a, b, objective="transport")[0].item(), 0)

    def test_prototype_weights_and_short_bags(self):
        x = torch.tensor([[1.], [3.]])
        w = torch.tensor([0.1, 0.9])
        center, mass = prototypes(x, w, k=1)
        self.assertEqual(center.item(), 2)
        self.assertEqual(mass.item(), 1)
        center, mass = prototypes(x, w, k=4)
        self.assertEqual(center.shape, (4, 1))
        torch.testing.assert_close(mass.sort().values, torch.tensor([0., 0., 0.1, 0.9]))

    def test_no_self_or_patient_when_required(self):
        rows = [Slide(str(i), str(i // 2), (0,), "train") for i in range(6)]
        rng = random.Random(4)
        self.assertEqual(set(candidate_pool(rows, 0, 5, rng)), set(range(1, 6)))
        self.assertEqual(set(candidate_pool(rows, 0, 4, rng, True)), set(range(2, 6)))
        with self.assertRaises(ValueError):
            candidate_pool(rows, 0, 6, rng)

    def test_minimum_cost(self):
        cache = [Summary(torch.tensor([[float(v)]]), torch.ones(1), None, None) for v in (1, 5, 2)]
        args = SimpleNamespace(pair="min", representation="attention", eps=0.5,
                               iterations=100, objective="regularized")
        self.assertEqual(retrieve(cache, 0, [1, 2], args)[0], 2)
        args.pair = "max"
        self.assertEqual(retrieve(cache, 0, [1, 2], args)[0], 1)

    def test_patient_disjoint_holdouts(self):
        rows = [Slide(str(i), str(i // 2), (i // 2 % 2,), "") for i in range(200)]
        result = assign(rows, "nsclc", 42)
        self.assertEqual(result, assign(rows, "nsclc", 42))
        self.assertNotEqual(result, assign(rows, "nsclc", 43))
        self.assertEqual(len({(r.patient, r.split) for r in result}), 100)
        self.assertEqual(sum(r.split == "train" for r in result), 120)

    def test_retrieval_ablations(self):
        cache = []
        for vec in [[1., 0.], [0., 1.], [1., 0.1]]:
            v = torch.tensor(vec)
            cache.append(Summary(torch.stack([v, v * 0]), torch.tensor([1., 0.]), v, v))
        for mode in ("mean", "embedding", "cosine", "uniform", "centroid", "chamfer", "energy"):
            args = SimpleNamespace(pair="min", representation=mode, eps=0.5, iterations=10,
                                   objective="regularized")
            self.assertEqual(retrieve(cache, 0, [1, 2], args)[0], 2, mode)

    def test_mutation_strata_and_patient_scores(self):
        rows = [Slide(str(i), str(i), (i % 2, i % 3 == 0, i % 4 == 0), "") for i in range(200)]
        split = assign(rows, "kirc-mutations", 9)
        self.assertEqual([sum(r.split == s for r in split) for s in ("train", "val", "test")],
                         [130, 20, 50])
        slides = [Slide("a", "p", (1, 1, 1), "test"), Slide("b", "p", (1, 1, 1), "test"),
                  Slide("c", "q", (0, 0, 0), "test")]
        probs = [[0.2] * 3, [0.9] * 3, [0.4] * 3]
        self.assertEqual(metrics(slides, probs, True)["f1"], 1.0)

    def test_cross_split_patient_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "split.csv"
            write_manifest(path, [Slide("a", "p", (0,), "train"), Slide("b", "p", (0,), "test")], "nsclc")
            with self.assertRaisesRegex(ValueError, "crosses splits"):
                read_manifest(path, "nsclc")

    def test_legacy_bag_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = Slide("sim", "patient", (0,), "train")
            x = torch.randn(2, 8)
            for data in [x, {"features": x}, {"l3": x}, {"l34": torch.cat([x, x], dim=1)}]:
                torch.save(data, Path(tmp) / "sim.pt")
                torch.testing.assert_close(load_bag(tmp, row, "cpu", 8), x)

    def test_attention_is_a_distribution(self):
        for cls in MODELS.values():
            model = cls(8, 3).eval()
            for n in (1, 10):
                logits, attention, _ = model(torch.randn(n, 8))
                self.assertEqual(logits.shape, (3,))
                self.assertEqual(attention.shape, (n,))
                self.assertTrue((attention >= 0).all())
                self.assertAlmostEqual(attention.sum().item(), 1.0, places=5)

    def test_macro_metrics(self):
        rows = [Slide(str(i), str(i), (int(i == 3),), "test") for i in range(4)]
        result = metrics(rows, [[0.8, 0.2]] * 4, False)
        self.assertEqual(result["acc"], 0.5)
        self.assertAlmostEqual(result["f1"], 3 / 7)

    def test_comparison_examples(self):
        x, z = torch.ones(6, 4), torch.zeros(4, 4)
        y, t = torch.eye(2)
        bag, label = slide_mix(x, z, y, t, 0.5)
        torch.testing.assert_close(bag.mean(), label[0])
        self.assertEqual(mixup(x, z, y, t, 0.5)[0].shape, (4, 4))
        self.assertEqual(component_mix(x[:4], z, y, t, 0.5)[1].sum(), 1)
        self.assertEqual(bag_transform(x, z, torch.rand(6), torch.rand(4), 2)[0].shape, (8, 4))

    def test_train_reload_and_mask(self):
        for task, backbone in [("nsclc", "abmil"), ("cptac", "dsmil"), ("luad-mutations", "ilra")]:
            with self.subTest(task=task), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                create(root, task, dim=8)
                args = train.parser().parse_args([
                    "--features", str(root / "features"), "--manifest", str(root / "split.csv"),
                    "--task", task, "--model", backbone, "--out", str(root / "out"),
                    "--device", "cpu", "--dim", "8", "--epochs", "1", "--iterations", "5",
                ])
                with contextlib.redirect_stdout(io.StringIO()):
                    summary = train.run(args)
                opts = evaluate.parser().parse_args(["--run", str(root / "out/split_0"), "--device", "cpu"])
                result = evaluate.run(opts)
                for arm, values in result.items():
                    for key, score in values.items():
                        self.assertEqual(score, summary[arm][key]["mean"])
                for mode in ["random", "attention"]:
                    opts.mask_type, opts.mask = mode, 0.4
                    self.assertIn("alignmix", evaluate.run(opts))


if __name__ == "__main__":
    unittest.main()
