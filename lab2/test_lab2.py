from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from data_io import generate_data, load_data, save_json
from experiments import checked_solve, elastic_filter, greedy_flow, scenario_data
from main import choose_scenario
from verification import check_optimality, check_solution, find_capacity_cut


class Lab2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = generate_data()
        cls.base = checked_solve(cls.data)
        cls.critical = int(np.argmax(cls.base["flow"]))

    def test_variant_and_reproducibility(self):
        self.assertEqual(self.data["variant"], 11)
        self.assertEqual(self.data["seed"], 10121)
        self.assertEqual(self.data, generate_data())
        self.assertEqual(len(self.data["ports"]), 6)

    def test_base_has_primal_and_dual_certificate(self):
        self.assertEqual(self.base["status"], "optimal")
        self.assertAlmostEqual(self.base["objective"], 287.3)
        self.assertTrue(self.base["verification"]["ok"])
        self.assertTrue(self.base["optimality"]["ok"])
        self.assertEqual(len(self.base["verification"]["nodes"]), 6)
        self.assertEqual(len(self.base["verification"]["arcs"]), 12)
        self.assertAlmostEqual(sum(self.base["remaining"]), 30)

    def test_demand_growth_is_feasible(self):
        changed = scenario_data(self.data, "growth", self.critical)
        result = checked_solve(changed)
        self.assertTrue(result["verification"]["ok"])
        self.assertAlmostEqual(result["objective"], 395.14)
        self.assertAlmostEqual(sum(result["remaining"]), 11)
        self.assertAlmostEqual(sum(p["demand"] for p in changed["ports"]), 114)

    def test_overload_reroutes_one_container(self):
        changed = scenario_data(self.data, "overload", self.critical)
        result = checked_solve(changed)
        self.assertEqual(changed["arcs"][self.critical]["capacity"], 44)
        self.assertAlmostEqual(result["flow"][self.critical], 44)
        self.assertAlmostEqual(result["flow"][5], 1)
        self.assertAlmostEqual(result["objective"], 288.24)

    def test_outage_closes_most_loaded_arc(self):
        self.assertEqual(self.critical, 0)
        changed = scenario_data(self.data, "outage", self.critical)
        result = checked_solve(changed)
        self.assertEqual(result["status"], "optimal")
        self.assertAlmostEqual(result["flow"][self.critical], 0)
        self.assertAlmostEqual(result["objective"], 409.8)

    def test_stress_has_cut_certificate_despite_sufficient_stock(self):
        changed = scenario_data(self.data, "stress", self.critical)
        self.assertGreater(sum(p["supply"] for p in changed["ports"]),
                           sum(p["demand"] for p in changed["ports"]))
        result = checked_solve(changed)
        self.assertEqual(result["status"], "infeasible")
        self.assertNotIn("flow", result)
        cut = find_capacity_cut(changed)
        self.assertTrue(cut["infeasibility_proved"])
        self.assertAlmostEqual(cut["net_requirement"], 54)
        self.assertAlmostEqual(cut["incoming_capacity"], 45)
        self.assertAlmostEqual(cut["shortage_lower_bound"], 9)

    def test_elastic_filter_reaches_the_cut_lower_bound(self):
        changed = scenario_data(self.data, "stress", self.critical)
        with tempfile.TemporaryDirectory() as directory:
            result = elastic_filter(changed, Path(directory))
        self.assertAlmostEqual(result["minimum_shortage"], 9)
        self.assertTrue(result["minimum_shortage_certified_by_cut"])
        self.assertTrue(result["stage1_verification"]["ok"])
        self.assertTrue(result["verification"]["ok"])
        self.assertAlmostEqual(result["objective"], 494.04)
        self.assertEqual([r["repaired_demand"] for r in result["demand_changes"]], [54, 51])
        original_check = check_solution(changed, result["flow"], result["remaining"], result["objective"])
        self.assertFalse(original_check["ok"])

    def test_greedy_cost_is_compared_only_for_a_feasible_plan(self):
        result = greedy_flow(self.data)
        self.assertEqual(result["status"], "feasible")
        self.assertTrue(result["verification"]["ok"])
        self.assertAlmostEqual(result["objective"] - self.base["objective"], 9.4)

    def test_greedy_failure_does_not_prove_infeasibility(self):
        changed = scenario_data(self.data, "outage", self.critical)
        self.assertEqual(checked_solve(changed)["status"], "optimal")
        result = greedy_flow(changed)
        self.assertEqual(result["status"], "incomplete")
        self.assertAlmostEqual(result["unmet_total"], 5)

    def test_checker_rejects_balance_cost_and_bound_errors(self):
        x = np.asarray(self.base["flow"])
        rest = np.asarray(self.base["remaining"])
        cases = [(x + np.eye(1, len(x), 0).ravel(), rest, self.base["objective"]),
                 (x, rest, self.base["objective"] + 1),
                 (np.full(len(x), -1.0), rest, -100),
                 (np.full(len(x), 1000.0), rest, 1000),
                 (x, np.full(len(rest), -1.0), self.base["objective"])]
        for index, (flow, remaining, cost) in enumerate(cases):
            with self.subTest(case=index):
                self.assertFalse(check_solution(self.data, flow, remaining, cost)["ok"])

    def test_checker_rejects_wrong_potential(self):
        pi = np.asarray(self.base["potentials"]).copy()
        pi[4] += 1
        result = check_optimality(self.data, self.base["flow"], self.base["remaining"],
                                  pi, self.base["capacity_shadow"], self.base["objective"])
        self.assertFalse(result["ok"])

    def test_shadow_prices_predict_actual_capacity_changes(self):
        for k in (6, 9):
            changed = deepcopy(self.data)
            changed["arcs"][k]["capacity"] += 1
            result = checked_solve(changed)
            self.assertAlmostEqual(result["objective"] - self.base["objective"],
                                   self.base["capacity_shadow"][k], places=7)

    def test_port_potentials_predict_stock_and_demand_changes(self):
        for index, field, sign in [(0, "supply", -1), (1, "supply", -1),
                                    (4, "demand", 1), (5, "demand", 1)]:
            with self.subTest(port=index, field=field):
                changed = deepcopy(self.data)
                changed["ports"][index][field] += 1
                result = checked_solve(changed)
                self.assertAlmostEqual(result["objective"] - self.base["objective"],
                                       sign * self.base["potentials"][index], places=7)

    def test_data_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            save_json(path, self.data)
            self.assertEqual(load_data(path), self.data)
            cases = [("from", "Неизвестный порт"), ("capacity", -1), ("cost", 0)]
            for field, value in cases:
                with self.subTest(field=field):
                    changed = deepcopy(self.data)
                    changed["arcs"][0][field] = value
                    save_json(path, changed)
                    with self.assertRaises(ValueError):
                        load_data(path)

    def test_interactive_input_repeats_after_wrong_choice(self):
        with patch("builtins.input", side_effect=["не число", "8", "5"]):
            with redirect_stdout(io.StringIO()) as output:
                result = choose_scenario()
        self.assertEqual(result, "stress")
        self.assertEqual(output.getvalue().count("Введите число от 0 до 5."), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
