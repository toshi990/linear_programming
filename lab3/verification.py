import numpy as np


def verify(data, result, require_integer=True, tolerance=1e-6):
    n, hours = len(data["generators"]), len(data["demand"])
    arrays = [np.asarray(result[k], dtype=float) for k in ("power", "on", "startup")]
    if any(a.shape != (n, hours) or not np.isfinite(a).all() for a in arrays):
        return {"passed": False, "reason": "Некорректный размер или нечисловые значения плана."}
    p, u, y = arrays
    generators = data["generators"]
    available = np.asarray(data["available_power"], dtype=float)
    minimum = np.array([g["min_power"] for g in generators])[:, None]
    previous = np.column_stack(([g["initial_on"] for g in generators], u[:, :-1]))
    if result.get("formulation", "tight") == "common":
        limits = np.full_like(available, result["big_m_factor"] * max(g["max_power"] for g in generators))
    else:
        limits = available

    def positive_max(a):
        return float(max(0, np.max(a)))

    duration = data["period_hours"]
    components = {
        "variable_cost": float(np.sum(p * np.array([g["variable_cost"] for g in generators])[:, None]) * duration),
        "running_cost": float(np.sum(u * np.array([g["running_cost"] for g in generators])[:, None]) * duration),
        "startup_cost": float(np.sum(y * np.array([g["startup_cost"] for g in generators])[:, None])),
    }
    cost = sum(components.values())
    integrality = float(max(np.max(np.abs(u - np.rint(u))), np.max(np.abs(y - np.rint(y)))))
    checks = {"balance": float(np.max(np.abs(p.sum(axis=0) - data["demand"]))),
              "power_nonnegative": positive_max(-p), "physical_capacity": positive_max(p - available),
              "minimum_power": positive_max(minimum * u - p), "big_m_link": positive_max(p - limits * u),
              "on_lower": positive_max(-u), "on_upper": positive_max(u - 1),
              "startup_lower_bound": positive_max(-y), "startup_upper_bound": positive_max(y - 1),
              "startup_transition": positive_max(u - previous - y),
              "startup_requires_on": positive_max(y - u), "startup_requires_previous_off": positive_max(y + previous - 1),
              "objective_error": abs(cost - result["objective"])}
    if require_integer:
        checks["integrality"] = integrality
    passed = all(value <= tolerance for value in checks.values())
    return {"passed": passed, "tolerance": tolerance, "require_integer": require_integer,
            "violations": checks, "integrality_deviation": integrality,
            "fractional_on_count": int(np.sum(np.abs(u - np.rint(u)) > tolerance)),
            "fractional_startup_count": int(np.sum(np.abs(y - np.rint(y)) > tolerance)),
            "recalculated_objective": cost, "cost_components": components}


def capacity_certificate(data):
    capacity = np.asarray(data["available_power"], dtype=float).sum(axis=0)
    rows = [{"hour": t + 1, "demand": float(d), "available_power": float(capacity[t]),
             "shortfall": float(max(0, d - capacity[t]))} for t, d in enumerate(data["demand"])]
    return {"proves_infeasible": any(row["shortfall"] > 1e-6 for row in rows), "hours": rows}
