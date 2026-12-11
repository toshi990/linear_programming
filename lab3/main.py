import argparse
from pathlib import Path
import platform
import sys

if __package__:
    from .data_io import ROOT, load_data, save_json
    from .experiments import (SCENARIOS, benchmark, checked_solve, greedy_plan,
                             integrality_gap, scenario_data, state_enumeration)
    from .reporting import draw_benchmark, draw_plan, plan_rows, print_case, save_case, save_csv
else:
    from data_io import ROOT, load_data, save_json
    from experiments import (SCENARIOS, benchmark, checked_solve, greedy_plan,
                             integrality_gap, scenario_data, state_enumeration)
    from reporting import draw_benchmark, draw_plan, plan_rows, print_case, save_case, save_csv


def choose_scenario():
    choices = {"0": "all", **{str(i): name for i, name in enumerate(SCENARIOS, 1)}}
    print("0 — все сценарии")
    for i, title in enumerate(SCENARIOS.values(), 1):
        print(f"{i} — {title}")
    while True:
        answer = input("Выберите сценарий: ").strip()
        if answer in choices:
            return choices[answer]
        print("Введите число от 0 до 3.")


def run(data, args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"ЛР 3. Вариант {data['variant']}; seed={data['seed']}.")
    print(f"Генераторов: {len(data['generators'])}; часов: {len(data['demand'])}.")
    print("Цель: покрыть почасовой спрос с минимальными затратами на выработку, работу и пуски.", flush=True)
    scenario = choose_scenario() if args.interactive else args.scenario
    names = list(SCENARIOS) if scenario == "all" else [scenario]
    rows, summary = [], {}
    for name in names:
        changed = scenario_data(data, name)
        folder = output / name
        milp = checked_solve(changed, log_path=folder / "milp" / "solver.log")
        lp = checked_solve(changed, relaxation=True, log_path=folder / "lp" / "solver.log")
        greedy = greedy_plan(changed)
        save_case(changed, milp, folder / "milp")
        save_case(changed, lp, folder / "lp")
        save_json(folder / "greedy.json", greedy)
        if greedy["has_solution"]:
            save_csv(folder / "greedy_solution.csv", plan_rows(changed, greedy))
        if len(changed["generators"]) <= 8:
            exact = state_enumeration(changed)
            save_json(folder / "state_enumeration.json", exact)
            if milp["status"] == "optimal" and (exact["status"] != "optimal" or not exact["verification"]["passed"]
                                                or abs(exact["objective"] - milp["objective"]) > 1e-5):
                raise RuntimeError("MILP не совпала с независимым перебором состояний.")
        gap = integrality_gap(milp, lp)
        greedy_gap = (100 * (greedy["objective"] - milp["objective"]) / abs(milp["objective"])
                      if milp["status"] == "optimal" and greedy["has_solution"] and milp["objective"] else None)
        row = {"scenario": name, "milp_status": milp["status"], "milp_cost": milp["objective"],
               "lp_status": lp["status"], "lp_cost": lp["objective"], "integrality_gap_percent": gap,
               "milp_solver_gap": milp["solver_gap"], "milp_nodes": milp["nodes"],
               "greedy_status": greedy["status"], "greedy_cost": greedy["objective"], "greedy_gap_percent": greedy_gap,
               "milp_seconds": milp["seconds"], "lp_seconds": lp["seconds"], "greedy_seconds": greedy["seconds"],
               "milp_startups": sum(map(sum, milp["startup"])) if milp["has_solution"] else None}
        rows.append(row)
        summary[name] = {"milp": milp, "lp": lp, "greedy": greedy}
        print_case(changed, milp, SCENARIOS[name])
        if gap is not None:
            print(f"LP-релаксация: {lp['objective']:.3f} тыс. руб.; интегральный зазор: {gap:.3f}%.")
        if greedy_gap is not None:
            print(f"Жадный план: {greedy['objective']:.3f} тыс. руб.; проигрыш: {greedy_gap:.3f}%; "
                  f"время: {greedy['seconds']:.6f} с.")
        draw_plan(changed, milp, SCENARIOS[name], output / "figures" / f"{name}.png")
    save_csv(output / "scenarios.csv", rows)
    save_json(output / "summary.json", summary)
    print("\nСравнение формулировок и констант big-M...", flush=True)
    formulations = []
    for formulation, factor in [("tight", 1), ("common", 1), ("common", 10), ("common", 1000)]:
        key = f"{formulation}_{factor}"
        lp = checked_solve(data, relaxation=True, formulation=formulation, factor=factor,
                           log_path=output / "formulations" / key / "lp.log")
        milp = checked_solve(data, formulation=formulation, factor=factor,
                             log_path=output / "formulations" / key / "milp.log")
        save_case(data, lp, output / "formulations" / key / "lp")
        save_case(data, milp, output / "formulations" / key / "milp")
        formulations.append({"formulation": formulation, "factor": factor,
                             "M_max": max(g["max_power"] for g in data["generators"]) * factor,
                             "lp_cost": lp["objective"], "milp_cost": milp["objective"],
                             "integrality_gap_percent": integrality_gap(milp, lp), "status": milp["status"],
                             "seconds": milp["seconds"], "nodes": milp["nodes"], "solver_gap": milp["solver_gap"]})
    optimal = [r["milp_cost"] for r in formulations if r["status"] == "optimal"]
    if optimal and max(optimal) - min(optimal) > 1e-5:
        raise RuntimeError("Эквивалентные постановки дали разные стоимости.")
    save_csv(output / "formulations.csv", formulations)
    if not args.skip_benchmark:
        print("\nЭксперимент с ростом числа генераторов...", flush=True)
        measurements, runs = benchmark(data, output / "benchmark", args.repetitions, args.benchmark_time_limit)
        save_csv(output / "benchmark.csv", measurements)
        save_csv(output / "benchmark_runs.csv", runs)
        draw_benchmark(measurements, output / "figures" / "benchmark.png", args.repetitions)
    save_json(output / "environment.json", {"python": platform.python_version(),
              "highs": milp["highs_version"],
              "benchmark_repetitions": args.repetitions, "benchmark_time_limit": args.benchmark_time_limit})
    print(f"\nПланы, проверки, графики и логи сохранены: {output}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Включение генераторов с затратами на пуск")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "variant11.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--scenario", choices=["all", *SCENARIOS], default="all")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--benchmark-time-limit", type=float, default=5)
    args = parser.parse_args()
    try:
        if args.repetitions < 1 or not 0 < args.benchmark_time_limit <= 300:
            raise ValueError("Нужны положительное число повторов и лимит от 0 до 300 секунд.")
        return run(load_data(args.data), args)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nВвод завершён.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
