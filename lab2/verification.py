from itertools import combinations

import numpy as np

TOL = 1e-7


def check_solution(data, flow, remaining, objective):
    x, rest = np.asarray(flow, dtype=float), np.asarray(remaining, dtype=float)
    n, m = len(data["ports"]), len(data["arcs"])
    if x.shape != (m,) or rest.shape != (n,) or not np.isfinite(np.r_[x, rest, objective]).all():
        raise ValueError("Некорректные размеры или числа в найденном плане.")
    incoming, outgoing = np.zeros(n), np.zeros(n)
    ids = {p["id"]: i for i, p in enumerate(data["ports"])}
    arcs = []
    for k, arc in enumerate(data["arcs"]):
        incoming[ids[arc["to"]]] += x[k]
        outgoing[ids[arc["from"]]] += x[k]
        violation = float(max(0.0, -x[k], x[k] - arc["capacity"]))
        arcs.append({"from": arc["from"], "to": arc["to"], "flow": float(x[k]),
                     "capacity": arc["capacity"], "violation": violation, "ok": violation <= TOL})
    nodes = []
    for i, port in enumerate(data["ports"]):
        residual = port["supply"] + incoming[i] - outgoing[i] - port["demand"] - rest[i]
        nodes.append({"port": port["id"], "supply": port["supply"], "demand": port["demand"],
                      "incoming": float(incoming[i]), "outgoing": float(outgoing[i]),
                      "remaining": float(rest[i]), "balance_residual": float(residual),
                      "ok": bool(abs(residual) <= TOL and rest[i] >= -TOL)})
    value = float(sum(arc["cost"] * amount for arc, amount in zip(data["arcs"], x)))
    error = abs(value - objective)
    return {"ok": all(r["ok"] for r in arcs + nodes) and error <= TOL,
            "tolerance": TOL, "objective_recalculated": value, "objective_error": error,
            "max_balance_residual": max(abs(r["balance_residual"]) for r in nodes),
            "max_arc_violation": max(r["violation"] for r in arcs),
            "max_remaining_violation": float(max(0.0, -rest.min())),
            "nodes": nodes, "arcs": arcs}


def check_optimality(data, flow, remaining, potentials, shadows, objective):
    x, rest = np.asarray(flow, dtype=float), np.asarray(remaining, dtype=float)
    pi, z = np.asarray(potentials, dtype=float), -np.asarray(shadows, dtype=float)
    n, m = len(data["ports"]), len(data["arcs"])
    if x.shape != (m,) or z.shape != (m,) or rest.shape != (n,) or pi.shape != (n,):
        raise ValueError("Некорректные размеры двойственных оценок.")
    if not np.isfinite(np.r_[x, rest, pi, z, objective]).all():
        raise ValueError("В двойственных оценках есть неконечные числа.")
    ids = {p["id"]: i for i, p in enumerate(data["ports"])}
    reduced = np.array([arc["cost"] + pi[ids[arc["from"]]] - pi[ids[arc["to"]]] + z[k]
                        for k, arc in enumerate(data["arcs"])])
    capacity = np.array([arc["capacity"] for arc in data["arcs"]])
    rhs = np.array([p["demand"] - p["supply"] for p in data["ports"]])
    value = float(rhs @ pi - capacity @ z)
    violation = float(max(0.0, -pi.min(), -z.min(), -reduced.min()))
    comp = float(np.max(np.abs(np.r_[x * reduced, rest * pi, z * (capacity - x)])))
    gap = abs(value - objective)
    return {"ok": max(violation, comp, gap) <= TOL, "tolerance": TOL,
            "dual_objective": value, "duality_gap": gap,
            "max_dual_violation": violation, "max_complementarity_error": comp,
            "reduced_costs": reduced.tolist()}


def find_capacity_cut(data):
    ports = data["ports"]
    if len(ports) > 16:
        return {"infeasibility_proved": False, "reason": "Полный перебор разрезов рассчитан на сети до 16 портов."}
    best = {"infeasibility_proved": False, "shortage_lower_bound": 0.0}
    for size in range(1, len(ports) + 1):
        for subset in combinations(ports, size):
            ids = {p["id"] for p in subset}
            need = sum(p["demand"] - p["supply"] for p in subset)
            crossing = [arc for arc in data["arcs"] if arc["from"] not in ids and arc["to"] in ids]
            capacity = sum(arc["capacity"] for arc in crossing)
            deficit = need - capacity
            if deficit > best["shortage_lower_bound"] + TOL:
                best = {"infeasibility_proved": True, "ports": sorted(ids),
                        "net_requirement": need, "incoming_capacity": capacity,
                        "shortage_lower_bound": deficit,
                        "incoming_arcs": [{"from": a["from"], "to": a["to"], "capacity": a["capacity"]}
                                          for a in crossing]}
    return best
