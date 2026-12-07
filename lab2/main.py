import argparse
import platform
from pathlib import Path
import sys

import numpy as np

from data_io import ROOT, load_data, save_json
from experiments import (SCENARIOS, checked_solve, elastic_filter, greedy_flow,
                         marginal_experiments, scenario_data)
from reporting import draw_network, print_case, save_case, save_csv


def choose_scenario():
    choices = {"0": "all", **{str(i): name for i, name in enumerate(SCENARIOS, 1)}}
    print("0 — все сценарии")
    for i, title in enumerate(SCENARIOS.values(), 1):
        print(f"{i} — {title}")
    while True:
        answer = input("Выберите сценарий: ").strip()
        if answer in choices:
            return choices[answer]
        print("Введите число от 0 до 5.")


def run(data, scenario, output):
    output.mkdir(parents=True, exist_ok=True)
    print(f"ЛР 2. Вариант {data['variant']}; N={data['student']['N']}; seed={data['seed']}.")
    print(f"Портов: {len(data['ports'])}; направленных маршрутов: {len(data['arcs'])}.")
    print("Цель: покрыть потребности портов с минимальными затратами на перевозку пустых контейнеров.")
    base = checked_solve(data, output / "base" / "solver.log")
    save_case(data, base, output / "base")
    print_case(data, base, SCENARIOS["base"])
    if base["status"] != "optimal":
        print("Для выбора самой загруженной дуги нужен допустимый базовый план. Проверьте входные данные.")
        return 1
    critical = int(np.argmax(base["flow"]))
    arc = data["arcs"][critical]
    print(f"\nСамая загруженная дуга по объёму: {arc['from']} → {arc['to']}, "
          f"{base['flow'][critical]:g} контейнеров при ёмкости {arc['capacity']:g}.")
    save_json(output / "critical_arc.json", {"index": critical, "from": arc["from"], "to": arc["to"],
              "flow": base["flow"][critical], "capacity": arc["capacity"], "criterion": "maximum_flow"})
    results = {"base": base}
    inputs = {"base": data}
    names = list(SCENARIOS)[1:] if scenario == "all" else [] if scenario == "base" else [scenario]
    for name in names:
        changed = scenario_data(data, name, critical)
        result = checked_solve(changed, output / name / "solver.log")
        results[name], inputs[name] = result, changed
        save_case(changed, result, output / name)
        print_case(changed, result, SCENARIOS[name])
    comparisons = []
    for name, result in results.items():
        changed = inputs[name]
        greedy = greedy_flow(changed)
        save_json(output / name / "greedy.json", greedy)
        gap = (greedy["objective"] - result["objective"]
               if greedy["status"] == "feasible" and result["status"] == "optimal" else None)
        comparisons.append({"scenario": name, "lp_status": result["status"],
                            "lp_cost": result["objective"], "greedy_status": greedy["status"],
                            "greedy_cost": greedy["objective"] if greedy["status"] == "feasible" else None,
                            "greedy_partial_cost": greedy["objective"], "unmet_containers": greedy["unmet_total"],
                            "cost_gap": gap,
                            "gap_percent": 100 * gap / result["objective"] if gap is not None and result["objective"] else None,
                            "lp_seconds": result["seconds"], "greedy_seconds": greedy["seconds"]})
        draw_network(changed, result.get("flow"), SCENARIOS[name], output / "figures" / f"{name}.png")
    save_csv(output / "greedy_comparison.csv", comparisons)
    base_greedy = comparisons[0]
    if base_greedy["cost_gap"] is not None:
        print(f"\nЖадный базовый план: {base_greedy['greedy_cost']:.3f} тыс. руб.; "
              f"зазор {base_greedy['cost_gap']:.3f} тыс. руб. ({base_greedy['gap_percent']:.2f}%).")
    marginals = marginal_experiments(data, base, output / "marginal_logs")
    save_csv(output / "capacity_marginals.csv", marginals)
    print("\nТеневые цены насыщенных дуг, тыс. руб. на дополнительный контейнер:")
    for row in marginals:
        if row["saturated"]:
            print(f"{row['from']} → {row['to']}: {row['shadow_price']:.3f}; "
                  f"фактическое изменение при +1: {row['actual_cost_change']:.3f}.")
    if "stress" in results and results["stress"]["status"] == "infeasible":
        folder = output / "elastic"
        repair = elastic_filter(inputs["stress"], folder)
        save_json(folder / "result.json", repair)
        save_json(folder / "repaired_data.json", repair["repaired_data"])
        save_json(folder / "verification.json", repair["verification"])
        save_csv(folder / "demand_changes.csv", repair["demand_changes"])
        save_csv(folder / "node_balances.csv", repair["verification"]["nodes"])
        save_csv(folder / "solution.csv", [{"from": a["from"], "to": a["to"], "flow": flow,
                                          "capacity": a["capacity"], "cost": a["cost"]}
                                         for a, flow in zip(repair["repaired_data"]["arcs"], repair["flow"])])
        draw_network(repair["repaired_data"], repair["flow"], "План после минимального сокращения заявок",
                     output / "figures" / "elastic.png")
        print(f"\nЭластичный фильтр: минимальное сокращение заявок — {repair['minimum_shortage']:.3f} контейнеров.")
        for row in repair["demand_changes"]:
            print(f"{row['port']}: {row['original_demand']:g} → {row['repaired_demand']:g}.")
        print(f"Затраты после сокращения заявок: {repair['objective']:.3f} тыс. руб.")
    rows = []
    for name, result in results.items():
        cost = result["objective"]
        rows.append({"scenario": name, "status": result["status"],
                     "demand_total": sum(p["demand"] for p in inputs[name]["ports"]),
                     "supply_total": sum(p["supply"] for p in inputs[name]["ports"]),
                     "objective_thousand_rub": cost,
                     "cost_change": None if cost is None else cost - base["objective"],
                     "change_percent": None if cost is None else 100 * (cost / base["objective"] - 1),
                     "iterations": result["iterations"], "seconds": result["seconds"]})
    save_csv(output / "scenarios.csv", rows)
    save_json(output / "summary.json", results)
    save_json(output / "environment.json", {"python": platform.python_version(), "highs": base["highs_version"]})
    print(f"\nПланы, проверки, сценарии, схемы и логи сохранены: {output}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Перераспределение пустых контейнеров между портами")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "variant11.json")
    parser.add_argument("--scenario", choices=["all", *SCENARIOS], default="all")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    try:
        data = load_data(args.data)
        scenario = choose_scenario() if args.interactive else args.scenario
        return run(data, scenario, args.output.resolve())
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nВвод завершён.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
