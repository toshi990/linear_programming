from pathlib import Path
from time import perf_counter

import highspy
import numpy as np


def linking_limits(data, formulation="tight", factor=10):
    if formulation == "tight":
        return np.asarray(data["available_power"], dtype=float)
    if formulation != "common" or not np.isfinite(factor) or factor < 1:
        raise ValueError("Нужна постановка tight или common с множителем M не меньше 1.")
    return np.full((len(data["generators"]), len(data["demand"])),
                   factor * max(g["max_power"] for g in data["generators"]))


def build_model(data, relaxation=False, formulation="tight", factor=10):
    generators, demand = data["generators"], data["demand"]
    n, hours = len(generators), len(demand)
    size = n * hours
    duration = data["period_hours"]
    limits = linking_limits(data, formulation, factor)
    available = np.asarray(data["available_power"], dtype=float)
    costs = np.r_[np.repeat([g["variable_cost"] * duration for g in generators], hours),
                  np.repeat([g["running_cost"] * duration for g in generators], hours),
                  np.repeat([g["startup_cost"] for g in generators], hours)]
    row_start, indices, values, lower, upper, row_names = [0], [], [], [], [], []

    def add_row(entries, lb, ub, name):
        for col, value in entries:
            if value:
                indices.append(col)
                values.append(value)
        row_start.append(len(indices))
        lower.append(lb)
        upper.append(ub)
        row_names.append(name)

    for t, d in enumerate(demand):
        add_row([(g * hours + t, 1) for g in range(n)], d, d, f"demand_{t + 1}")
    for g, generator in enumerate(generators):
        for t in range(hours):
            p, u, y = g * hours + t, size + g * hours + t, 2 * size + g * hours + t
            add_row([(p, 1), (u, -limits[g, t])], -np.inf, 0, f"switch_{g + 1}_{t + 1}")
            add_row([(p, 1), (u, -generator["min_power"])], 0, np.inf, f"minimum_{g + 1}_{t + 1}")
            entries = [(y, 1), (u, -1)] + ([(u - 1, 1)] if t else [])
            add_row(entries, 0 if t else -generator["initial_on"], np.inf, f"start_lower_{g + 1}_{t + 1}")
            add_row([(y, 1), (u, -1)], -np.inf, 0, f"start_on_{g + 1}_{t + 1}")
            add_row([(y, 1)] + ([(u - 1, 1)] if t else []), -np.inf,
                    1 if t else 1 - generator["initial_on"], f"start_off_{g + 1}_{t + 1}")
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = 3 * size, len(lower)
    lp.col_cost_ = costs
    lp.col_lower_ = np.zeros(3 * size)
    lp.col_upper_ = np.r_[available.ravel(), np.ones(2 * size)]
    lp.row_lower_, lp.row_upper_ = lower, upper
    lp.col_names_ = [f"{kind}_{g + 1}_{t + 1}" for kind in ("power", "on", "startup")
                     for g in range(n) for t in range(hours)]
    lp.row_names_ = row_names
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.asarray(row_start, dtype=np.int32)
    lp.a_matrix_.index_ = np.asarray(indices, dtype=np.int32)
    lp.a_matrix_.value_ = np.asarray(values, dtype=float)
    if not relaxation:
        lp.integrality_ = [highspy.HighsVarType.kContinuous] * size + [highspy.HighsVarType.kInteger] * (2 * size)
    return lp


def solve(data, relaxation=False, formulation="tight", factor=10, log_path=None, time_limit=30):
    start_total = perf_counter()
    lp = build_model(data, relaxation, formulation, factor)
    solver = highspy.Highs()
    options = {"presolve": "on", "threads": 1, "random_seed": data["seed"],
               "time_limit": float(time_limit), "mip_rel_gap": 1e-9, "mip_abs_gap": 1e-7,
               "mip_feasibility_tolerance": 1e-7, "primal_feasibility_tolerance": 1e-8,
               "dual_feasibility_tolerance": 1e-8,
               "log_to_console": False, "output_flag": log_path is not None}
    if relaxation:
        options.update(solver="simplex", simplex_strategy=1)
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("", encoding="utf-8")
        options["log_file"] = str(log_path)
    for key, value in options.items():
        if solver.setOptionValue(key, value) != highspy.HighsStatus.kOk:
            raise RuntimeError(f"Не удалось задать параметр HiGHS {key}.")
    if solver.passModel(lp) != highspy.HighsStatus.kOk:
        raise RuntimeError("HiGHS не принял модель.")
    if log_path is not None and solver.writeModel(str(log_path.with_suffix(".lp"))) != highspy.HighsStatus.kOk:
        raise RuntimeError("Не удалось сохранить модель.")
    start = perf_counter()
    if solver.run() == highspy.HighsStatus.kError:
        raise RuntimeError("Ошибка решения HiGHS.")
    seconds = perf_counter() - start
    info, solution, status = solver.getInfo(), solver.getSolution(), solver.getModelStatus()
    names = {highspy.HighsModelStatus.kOptimal: "optimal", highspy.HighsModelStatus.kInfeasible: "infeasible",
             highspy.HighsModelStatus.kUnbounded: "unbounded", highspy.HighsModelStatus.kTimeLimit: "time_limit",
             highspy.HighsModelStatus.kUnboundedOrInfeasible: "infeasible_or_unbounded"}
    feasible = bool(solution.value_valid and info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible)

    def finite(value):
        return float(value) if np.isfinite(value) else None

    result = {"status": names.get(status, solver.modelStatusToString(status)), "has_solution": feasible,
              "relaxation": relaxation, "formulation": formulation, "big_m_factor": factor,
              "objective": finite(solver.getObjectiveValue()) if feasible else None,
              "seconds": seconds, "total_seconds": perf_counter() - start_total,
              "nodes": int(info.mip_node_count) if not relaxation else None,
              "solver_gap": finite(info.mip_gap) if not relaxation else None,
              "dual_bound": finite(info.mip_dual_bound) if not relaxation else None,
              "lp_iterations": int(info.simplex_iteration_count), "highs_version": solver.version(),
              "columns": lp.num_col_, "rows": lp.num_row_, "nonzeros": len(lp.a_matrix_.value_)}
    if feasible:
        n, hours = len(data["generators"]), len(data["demand"])
        arrays = np.asarray(solution.col_value).reshape(3, n, hours)
        result.update(power=arrays[0].tolist(), on=arrays[1].tolist(), startup=arrays[2].tolist())
    return result
