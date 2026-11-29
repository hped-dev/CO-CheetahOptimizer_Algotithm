import unittest
import numpy as np

from src.benchmarks import ackley, beale, rastrigin, rosenbrock, sphere
from src.co_algorithm import cheetah_optimizer


class TestBenchmarks(unittest.TestCase):
    def test_known_optima(self):
        self.assertAlmostEqual(sphere(np.zeros(10)), 0.0, places=12)
        self.assertAlmostEqual(rastrigin(np.zeros(10)), 0.0, places=12)
        self.assertAlmostEqual(ackley(np.zeros(10)), 0.0, places=12)
        self.assertAlmostEqual(rosenbrock(np.ones(10)), 0.0, places=12)
        self.assertAlmostEqual(beale(np.array([3.0, 0.5])), 0.0, places=12)


class TestCheetahOptimizer(unittest.TestCase):
    def test_fes_budget_is_exact(self):
        calls = {"count": 0}

        def objective(x):
            calls["count"] += 1
            return float(np.sum(x**2))

        result = cheetah_optimizer(
            objective, -5.0, 5.0, dim=4, n=6, m=2, max_fes=37, seed=123
        )
        self.assertEqual(result["fes"], 37)
        self.assertEqual(calls["count"], 37)
        self.assertEqual(result["curve_fes"][0], 6)
        self.assertEqual(result["curve_fes"][-1], 37)
        self.assertEqual(len(result["curve_fes"]), 37 - 6 + 1)

    def test_reproducibility(self):
        kwargs = dict(fobj=sphere, lb=-5, ub=5, dim=5, n=6, m=2,
                      max_fes=100, seed=999)
        first = cheetah_optimizer(**kwargs)
        second = cheetah_optimizer(**kwargs)
        self.assertEqual(first["best_cost"], second["best_cost"])
        np.testing.assert_array_equal(first["best_pos"], second["best_pos"])
        np.testing.assert_array_equal(first["curve_fes"], second["curve_fes"])
        np.testing.assert_array_equal(first["curve_best"], second["curve_best"])

    def test_best_curve_is_nonincreasing(self):
        result = cheetah_optimizer(sphere, -5, 5, dim=5, n=6, m=2,
                                   max_fes=100, seed=321)
        self.assertTrue(np.all(np.diff(result["curve_best"]) <= 1e-15))

    def test_improvement_rule_respects_budget(self):
        result = cheetah_optimizer(
            sphere, -5.0, 5.0, dim=2, n=6, m=2, max_fes=500,
            use_improvement_rule=True, seed=77
        )
        self.assertEqual(result["fes"], 500)
        self.assertTrue(np.all(np.diff(result["curve_best"]) <= 1e-15))

    def test_rejects_invalid_budget(self):
        with self.assertRaises(ValueError):
            cheetah_optimizer(sphere, -5, 5, dim=3, n=6, max_fes=5)


if __name__ == "__main__":
    unittest.main()
