from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np

if __package__:
    from .data_io import generate_data, load_data, validate_data
    from .experiments import checked_solve, greedy_plan, scenario_data, scaled_data, state_enumeration
    from .model import linking_limits
    from .verification import capacity_certificate, verify
else:
    from data_io import generate_data, load_data, validate_data
    from experiments import checked_solve, greedy_plan, scenario_data, scaled_data, state_enumeration
    from model import linking_limits
    from verification import capacity_certificate, verify


class CommitmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = generate_data()
        cls.base = checked_solve(cls.data)
        cls.lp = checked_solve(cls.data, relaxation=True)

    def test_saved_data_reproduced_by_seed(self):
        saved = load_data(Path(__file__).resolve().parent / "data" / "variant11.json")
        self.assertEqual(saved, self.data)

    def test_base_matches_independent_state_enumeration(self):
        exact = state_enumeration(self.data)
        self.assertEqual(self.base["status"], "optimal")
        self.assertTrue(exact["verification"]["passed"])
        self.assertAlmostEqual(self.base["objective"], exact["objective"], places=6)
        self.assertAlmostEqual(self.base["dual_bound"], self.base["objective"], places=6)

    def test_relaxation_bound_is_fractional(self):
        self.assertEqual(self.lp["status"], "optimal")
        self.assertLess(self.lp["objective"], self.base["objective"])
        self.assertGreater(self.lp["verification"]["fractional_on_count"], 0)
        self.assertFalse(verify(self.data, self.lp)["passed"])

    def test_equivalent_big_m_and_weaker_relaxation(self):
        common = checked_solve(self.data, formulation="common")
        relaxed = checked_solve(self.data, formulation="common", relaxation=True)
        self.assertAlmostEqual(common["objective"], self.base["objective"], places=6)
        self.assertLess(relaxed["objective"], self.lp["objective"])

    def test_deficit_uses_fourth_generator_and_matches_enumeration(self):
        data = scenario_data(self.data, "deficit")
        result = checked_solve(data)
        self.assertEqual(result["status"], "optimal")
        self.assertGreater(result["objective"], self.base["objective"])
        self.assertAlmostEqual(sum(self.base["on"][3]), 0, places=6)
        self.assertGreater(sum(result["on"][3]), 0)
        self.assertAlmostEqual(result["objective"], state_enumeration(data)["objective"], places=6)

    def test_stress_has_capacity_certificate(self):
        data = scenario_data(self.data, "stress")
        result = checked_solve(data)
        self.assertEqual(result["status"], "infeasible")
        self.assertFalse(result["has_solution"])
        self.assertIsNone(result["objective"])
        certificate = capacity_certificate(data)
        self.assertTrue(certificate["proves_infeasible"])
        self.assertAlmostEqual(certificate["hours"][5]["shortfall"], 93)
        self.assertEqual(state_enumeration(data)["status"], "infeasible")

    def test_greedy_is_feasible_but_has_extra_start(self):
        result = greedy_plan(self.data)
        self.assertTrue(result["verification"]["passed"])
        self.assertGreater(result["objective"], self.base["objective"])
        self.assertGreater(sum(map(sum, result["startup"])), sum(map(sum, self.base["startup"])))

    def test_checker_detects_balance_error(self):
        damaged = deepcopy(self.base)
        damaged["power"][0][0] += 1
        check = verify(self.data, damaged)
        self.assertFalse(check["passed"])
        self.assertGreater(check["violations"]["balance"], 0.9)

    def test_checker_detects_power_from_switched_off_unit(self):
        damaged = deepcopy(self.base)
        damaged["on"][0][0] = 0
        check = verify(self.data, damaged)
        self.assertFalse(check["passed"])
        self.assertGreater(check["violations"]["big_m_link"], 0)

    def test_checker_detects_missing_startup(self):
        damaged = deepcopy(self.base)
        damaged["startup"][0][0] = 0
        self.assertGreater(verify(self.data, damaged)["violations"]["startup_transition"], 0.9)

    def test_checker_detects_spurious_startup(self):
        damaged = deepcopy(self.base)
        damaged["startup"][0][1] = 1
        self.assertGreater(verify(self.data, damaged)["violations"]["startup_requires_previous_off"], 0.9)

    def test_checker_detects_wrong_cost_and_nonfinite_values(self):
        damaged = deepcopy(self.base)
        damaged["objective"] += 2
        self.assertFalse(verify(self.data, damaged)["passed"])
        damaged["power"][0][0] = float("nan")
        self.assertFalse(verify(self.data, damaged)["passed"])

    def test_initially_running_generator_needs_no_initial_start(self):
        data = deepcopy(self.data)
        data["generators"][0]["initial_on"] = 1
        result = checked_solve(data)
        self.assertAlmostEqual(result["startup"][0][0], 0)
        self.assertAlmostEqual(self.base["objective"] - result["objective"],
                               data["generators"][0]["startup_cost"], places=6)

    def test_zero_demand_and_zero_capacity(self):
        data = deepcopy(self.data)
        data["demand"] = [0] * len(data["demand"])
        data["available_power"] = np.zeros_like(data["available_power"]).tolist()
        result = checked_solve(data)
        self.assertEqual(result["status"], "optimal")
        self.assertAlmostEqual(result["objective"], 0)
        self.assertAlmostEqual(greedy_plan(data)["objective"], 0)

    def test_scaling_preserves_load_level(self):
        data = validate_data(scaled_data(self.data, 20))
        self.assertEqual(len(data["generators"]), 20)
        self.assertEqual(data, scaled_data(self.data, 20))
        ratio = max(data["demand"]) / sum(g["max_power"] for g in data["generators"])
        original = max(self.data["demand"]) / sum(g["max_power"] for g in self.data["generators"])
        self.assertAlmostEqual(ratio, original, places=4)

    def test_bad_input_and_unsafe_m_rejected(self):
        for field, value in [("demand", [-1] * 12), ("available_power", [[1]]), ("period_hours", 0)]:
            data = deepcopy(self.data)
            data[field] = value
            with self.assertRaises(ValueError):
                validate_data(data)
        with self.assertRaises(ValueError):
            linking_limits(self.data, "common", 0.5)


if __name__ == "__main__":
    unittest.main()
