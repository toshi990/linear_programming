from copy import deepcopy
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from .data_io import save_json
    from .model import solve
    from .verification import capacity_certificate, verify
else:
    from data_io import save_json
    from model import solve
    from verification import capacity_certificate, verify

SCENARIOS = {"base": "Базовый", "deficit": "Снижение мощности Г1", "stress": "Рост спроса и отключение Г2"}


def scenario_data(data, name):
    changed = deepcopy(data)
    if name == "base":
        return changed
    if name not in SCENARIOS:
        raise ValueError("Неизвестный сценарий.")
    if name == "stress" and len(data["generators"]) < 2:
        raise ValueError("Для стрессового сценария нужны как минимум два генератора.")
    for t in range(4, min(8, len(changed["demand"]))):
        changed["available_power"][0][t] *= 0.8
    if name == "stress":
        changed["demand"] = [round(d * 1.2, 6) for d in changed["demand"]]
        for t in range(5, min(7, len(changed["demand"]))):
            changed["available_power"][1][t] = 0
    return changed


def checked_solve(data, **kwargs):
    result = solve(data, **kwargs)
    if result["has_solution"]:
        result["verification"] = verify(data, result, not result["relaxation"])
        if not result["verification"]["passed"]:
            raise RuntimeError("Независимая проверка найденного решения не пройдена.")
    if result["status"] == "infeasible":
        result["capacity_certificate"] = capacity_certificate(data)
    return result


def dispatch(data, hour, state):
    generators = data["generators"]
    p = np.array([g["min_power"] * state[i] for i, g in enumerate(generators)], dtype=float)
    available = np.asarray(data["available_power"], dtype=float)[:, hour] * state
    demand = data["demand"][hour]
    if np.any(p > available + 1e-8) or p.sum() > demand + 1e-8 or available.sum() < demand - 1e-8:
        return None
    remaining = demand - p.sum()
    for i in sorted(range(len(generators)), key=lambda i: (generators[i]["variable_cost"], i)):
        increment = min(remaining, available[i] - p[i])
        p[i] += increment
        remaining -= increment
    return p if abs(remaining) < 1e-6 else None


def greedy_plan(data):
    start = perf_counter()
    generators, hours = data["generators"], len(data["demand"])
    n = len(generators)
    power, on, startup = np.zeros((3, n, hours))
    previous = np.array([g["initial_on"] for g in generators], dtype=int)
    for t in range(hours):
        available = np.asarray(data["available_power"], dtype=float)[:, t]
        candidates = [i for i, g in enumerate(generators) if available[i] >= g["min_power"] and available[i] > 0]
        duration = data["period_hours"]
        candidates.sort(key=lambda i: (generators[i]["variable_cost"] +
                        (generators[i]["running_cost"] * duration + generators[i]["startup_cost"] * (1 - previous[i]))
                        / (available[i] * duration), i))
        state = np.zeros(n, dtype=int)
        for i in candidates:
            if np.dot(state, available) >= data["demand"][t] - 1e-8:
                break
            state[i] = 1
        p = dispatch(data, t, state)
        if p is None:
            return {"status": "failed", "has_solution": False, "objective": None,
                    "failed_hour": t + 1, "seconds": perf_counter() - start}
        power[:, t], on[:, t], startup[:, t] = p, state, np.maximum(state - previous, 0)
        previous = state
    cost = sum(np.sum(power[i]) * g["variable_cost"] * data["period_hours"] +
               np.sum(on[i]) * g["running_cost"] * data["period_hours"] +
               np.sum(startup[i]) * g["startup_cost"] for i, g in enumerate(generators))
    result = {"status": "feasible", "has_solution": True, "objective": float(cost),
              "power": power.tolist(), "on": on.tolist(), "startup": startup.tolist(),
              "formulation": "tight", "seconds": perf_counter() - start}
    result["verification"] = verify(data, result)
    if not result["verification"]["passed"]:
        raise RuntimeError("Проверка жадного плана не пройдена.")
    return result


def state_enumeration(data):
    n, hours = len(data["generators"]), len(data["demand"])
    if n > 8:
        raise ValueError("Проверка перебором предназначена для не более восьми генераторов.")
    states = list(product((0, 1), repeat=n))
    previous_cost = {tuple(g["initial_on"] for g in data["generators"]): 0.0}
    predecessors, plans = [], []
    for t in range(hours):
        current, parent, dispatches = {}, {}, {}
        for state in states:
            power = dispatch(data, t, np.array(state))
            if power is None:
                continue
            operating = sum((power[i] * g["variable_cost"] + state[i] * g["running_cost"])
                            * data["period_hours"] for i, g in enumerate(data["generators"]))
            candidates = [(cost + operating + sum(g["startup_cost"] * max(state[i] - old[i], 0)
                          for i, g in enumerate(data["generators"])), old) for old, cost in previous_cost.items()]
            if candidates:
                current[state], parent[state] = min(candidates)
                dispatches[state] = power.tolist()
        if not current:
            return {"status": "infeasible", "objective": None}
        predecessors.append(parent)
        plans.append(dispatches)
        previous_cost = current
    cost, state = min((cost, state) for state, cost in previous_cost.items())
    power, on = np.zeros((n, hours)), np.zeros((n, hours))
    for t in reversed(range(hours)):
        power[:, t], on[:, t] = plans[t][state], state
        state = predecessors[t][state]
    previous = np.column_stack(([g["initial_on"] for g in data["generators"]], on[:, :-1]))
    result = {"status": "optimal", "objective": float(cost), "power": power.tolist(),
              "on": on.tolist(), "startup": np.maximum(on - previous, 0).tolist(), "formulation": "tight"}
    result["verification"] = verify(data, result)
    return result


def integrality_gap(integer, relaxation):
    if integer["status"] != "optimal" or relaxation["status"] != "optimal":
        return None
    return 100 * (integer["objective"] - relaxation["objective"]) / abs(integer["objective"]) if integer["objective"] else 0.0


def scaled_data(data, count):
    rng = np.random.default_rng(data["seed"] + count)
    changed = deepcopy(data)
    changed["generators"], changed["available_power"] = [], []
    for i in range(count):
        g = deepcopy(data["generators"][i % len(data["generators"])] )
        g["id"] = f"Г{i + 1}"
        multiplier = float(rng.uniform(0.9, 1.1))
        g["max_power"] = round(g["max_power"] * multiplier, 2)
        g["min_power"] = round(g["min_power"] * multiplier, 2)
        for key in ("variable_cost", "running_cost", "startup_cost"):
            g[key] = round(g[key] * float(rng.uniform(0.9, 1.1)), 2)
        changed["generators"].append(g)
        changed["available_power"].append([g["max_power"]] * len(data["demand"]))
    ratio = sum(g["max_power"] for g in changed["generators"]) / sum(g["max_power"] for g in data["generators"])
    changed["demand"] = [round(d * ratio, 2) for d in data["demand"]]
    changed["seed"] = data["seed"] + count
    return changed


def benchmark(data, output, repetitions=3, time_limit=5):
    output = Path(output)
    rows, runs = [], []
    for count in (10, 20, 40):
        changed = scaled_data(data, count)
        folder = output / str(count)
        save_json(folder / "input.json", changed)
        for formulation in ("tight", "common"):
            lp = checked_solve(changed, relaxation=True, formulation=formulation,
                               log_path=folder / f"{formulation}_lp.log", time_limit=time_limit)
            save_json(folder / f"{formulation}_lp.json", lp)
            results = []
            for repeat in range(repetitions):
                result = checked_solve(changed, formulation=formulation,
                                       log_path=folder / f"{formulation}_{repeat + 1}.log", time_limit=time_limit)
                save_json(folder / f"{formulation}_{repeat + 1}.json", result)
                results.append(result)
                runs.append({"generators": count, "formulation": formulation, "repeat": repeat + 1,
                             **{key: result[key] for key in ("status", "objective", "seconds", "total_seconds", "solver_gap", "dual_bound", "nodes")}})
            objectives = [r["objective"] for r in results if r["objective"] is not None]
            gaps = [100 * r["solver_gap"] for r in results if r["solver_gap"] is not None]
            row = {"generators": count, "formulation": formulation, "columns": results[0]["columns"],
                   "rows": results[0]["rows"], "binary_variables": 2 * count * len(data["demand"]),
                   "lp_objective": lp["objective"], "milp_objective": min(objectives) if objectives else None,
                   "all_optimal": all(r["status"] == "optimal" for r in results),
                   "median_seconds": float(np.median([r["seconds"] for r in results])),
                   "min_seconds": min(r["seconds"] for r in results), "max_seconds": max(r["seconds"] for r in results),
                   "median_nodes": float(np.median([r["nodes"] for r in results])),
                   "maximum_final_solver_gap_percent": max(gaps) if gaps else None,
                   "integrality_gap_percent": integrality_gap(results[0], lp)}
            rows.append(row)
            print(f"Масштаб {count}, {formulation}: {row['median_seconds']:.4f} с; "
                  f"все запуски optimal: {row['all_optimal']}.", flush=True)
        a, b = rows[-2:]
        if a["all_optimal"] and b["all_optimal"] and abs(a["milp_objective"] - b["milp_objective"]) > 1e-5:
            raise RuntimeError("Эквивалентные постановки дали разные оптимальные значения.")
    return rows, runs
