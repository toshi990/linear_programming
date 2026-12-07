from copy import deepcopy
from time import perf_counter

import numpy as np

from model import build_model, solve_flow, solve_lp
from verification import TOL, check_optimality, check_solution, find_capacity_cut

SCENARIOS = {"base": "Базовый", "growth": "Рост спроса на 20%",
             "overload": "Сокращение ёмкости дуги на 20%", "outage": "Отказ дуги",
             "stress": "Отказ дуги и рост спроса на 20%"}


def checked_solve(data, log_path=None):
    result = solve_flow(data, log_path)
    if result["status"] == "optimal":
        result["verification"] = check_solution(data, result["flow"], result["remaining"], result["objective"])
        result["optimality"] = check_optimality(data, result["flow"], result["remaining"],
                                               result["potentials"], result["capacity_shadow"], result["objective"])
        if not result["verification"]["ok"] or not result["optimality"]["ok"]:
            raise RuntimeError("Не пройдена независимая проверка допустимости или оптимальности.")
    elif result["status"] == "infeasible":
        result["cut"] = find_capacity_cut(data)
    return result


def scenario_data(data, name, critical_arc):
    changed = deepcopy(data)
    if name in ("growth", "stress"):
        for port in changed["ports"]:
            port["demand"] *= 1.2
    if name in ("outage", "stress"):
        changed["arcs"][critical_arc]["capacity"] = 0
    if name == "overload":
        changed["arcs"][critical_arc]["capacity"] *= 0.8
    return changed


def greedy_flow(data):
    start = perf_counter()
    ports, arcs = data["ports"], data["arcs"]
    ids = {port["id"]: i for i, port in enumerate(ports)}
    paths = []

    def visit(source, current, path, seen):
        if path and ports[current]["demand"] > 0:
            paths.append((sum(arcs[k]["cost"] for k in path), source, current, tuple(path)))
        for k, arc in enumerate(arcs):
            target = ids[arc["to"]]
            if ids[arc["from"]] == current and target not in seen:
                visit(source, target, path + [k], seen | {target})

    for i, port in enumerate(ports):
        if port["supply"] > 0:
            visit(i, i, [], {i})
    supply = np.array([p["supply"] for p in ports], dtype=float)
    demand = np.array([p["demand"] for p in ports], dtype=float)
    capacity = np.array([a["capacity"] for a in arcs], dtype=float)
    flow = np.zeros(len(arcs))
    for _, source, target, path in sorted(paths):
        amount = min(supply[source], demand[target], min(capacity[k] - flow[k] for k in path))
        if amount <= TOL:
            continue
        supply[source] -= amount
        demand[target] -= amount
        for k in path:
            flow[k] += amount
    remaining = np.array([p["supply"] - p["demand"] for p in ports], dtype=float)
    for arc, amount in zip(arcs, flow):
        remaining[ids[arc["from"]]] -= amount
        remaining[ids[arc["to"]]] += amount
    cost = float(sum(a["cost"] * amount for a, amount in zip(arcs, flow)))
    check = check_solution(data, flow, remaining, cost)
    return {"status": "feasible" if check["ok"] else "incomplete", "flow": flow.tolist(),
            "remaining": remaining.tolist(), "unmet": demand.tolist(),
            "unmet_total": float(demand.sum()), "objective": cost,
            "seconds": perf_counter() - start, "verification": check}


def marginal_experiments(data, base, folder):
    rows = []
    for k, arc in enumerate(data["arcs"]):
        changed = deepcopy(data)
        changed["arcs"][k]["capacity"] += 1
        result = checked_solve(changed, folder / f"arc_{k + 1}_plus1.log")
        if result["status"] != "optimal":
            raise RuntimeError("Не получено решение при расширении пропускной способности.")
        actual = result["objective"] - base["objective"]
        shadow = base["capacity_shadow"][k]
        rows.append({"from": arc["from"], "to": arc["to"],
                     "flow": base["flow"][k], "capacity": arc["capacity"],
                     "saturated": abs(base["flow"][k] - arc["capacity"]) <= TOL,
                     "capacity_change": 1.0, "shadow_price": shadow,
                     "predicted_cost_change": shadow, "actual_cost_change": actual,
                     "prediction_error": actual - shadow})
    return rows


def elastic_filter(data, folder):
    first_model = build_model(data, elastic=True)
    first = solve_lp(first_model, data["seed"], folder / "minimum_shortage.log")
    if first["status"] != "optimal":
        raise RuntimeError("Не удалось найти минимальное смещение потребностей.")
    m, n = len(data["arcs"]), len(data["ports"])
    clients = first_model["clients"]

    def validate(result):
        values = np.asarray(result["values"])
        reductions = values[m + n:]
        original = np.array([data["ports"][i]["demand"] for i in clients])
        if (reductions < -TOL).any() or (reductions - original > TOL).any():
            raise RuntimeError("Некорректное смещение потребностей.")
        repaired = deepcopy(data)
        for i, amount in zip(clients, reductions):
            repaired["ports"][i]["demand"] -= float(amount)
        freight = float(sum(a["cost"] * value for a, value in zip(data["arcs"], values[:m])))
        check = check_solution(repaired, values[:m], values[m:m + n], freight)
        if not check["ok"]:
            raise RuntimeError("Исправленный план не прошёл независимую проверку.")
        return repaired, reductions, freight, check

    _, reductions1, _, check1 = validate(first)
    if abs(float(reductions1.sum()) - first["objective"]) > TOL:
        raise RuntimeError("Ошибка пересчёта минимального смещения.")
    second = solve_lp(build_model(data, elastic=True, shortage=first["objective"]), data["seed"],
                      folder / "minimum_freight.log")
    if second["status"] != "optimal":
        raise RuntimeError("Не найден план при минимальном смещении потребностей.")
    repaired, reductions, freight, check = validate(second)
    if abs(float(reductions.sum()) - first["objective"]) > TOL or abs(freight - second["objective"]) > TOL:
        raise RuntimeError("Ошибка проверки второй стадии эластичной модели.")
    cut = find_capacity_cut(data)
    proved = bool(cut["infeasibility_proved"]
                  and abs(first["objective"] - cut["shortage_lower_bound"]) <= TOL)
    demand_changes = [{"port": data["ports"][i]["id"], "original_demand": data["ports"][i]["demand"],
                       "reduction": float(amount), "repaired_demand": repaired["ports"][i]["demand"]}
                      for i, amount in zip(clients, reductions)]
    return {"status": "optimal", "minimum_shortage": first["objective"],
            "minimum_shortage_certified_by_cut": proved, "cut": cut,
            "objective": freight, "flow": second["values"][:m],
            "remaining": second["values"][m:m + n], "demand_changes": demand_changes,
            "repaired_data": repaired, "verification": check, "stage1_verification": check1}
