from pathlib import Path
from time import perf_counter

import highspy
import numpy as np


def build_model(data, elastic=False, shortage=None):
    ports, arcs = data["ports"], data["arcs"]
    n, m = len(ports), len(arcs)
    ids = {port["id"]: i for i, port in enumerate(ports)}
    clients = [i for i, port in enumerate(ports) if port["demand"] > 0] if elastic else []
    matrix = np.zeros((n, m + n + len(clients)))
    for k, arc in enumerate(arcs):
        matrix[ids[arc["from"]], k] = 1
        matrix[ids[arc["to"]], k] = -1
    matrix[:, m:m + n] = np.eye(n)
    for j, i in enumerate(clients):
        matrix[i, m + n + j] = -1
    rhs = np.array([p["supply"] - p["demand"] for p in ports], dtype=float)
    costs = np.r_[[a["cost"] for a in arcs], np.zeros(n + len(clients))]
    if elastic and shortage is None:
        costs[:] = 0
        costs[m + n:] = 1
    if shortage is not None:
        row = np.zeros(len(costs))
        row[m + n:] = 1
        matrix = np.vstack([matrix, row])
        rhs = np.r_[rhs, shortage]
    upper = np.r_[[a["capacity"] for a in arcs], np.full(n, np.inf),
                  [ports[i]["demand"] for i in clients]]
    return {"cost": costs, "matrix": matrix, "rhs": rhs, "upper": upper,
            "clients": clients, "arc_count": m, "port_count": n}


def solve_lp(model, seed, log_path=None):
    matrix, objective, rhs = model["matrix"], model["cost"], model["rhs"]
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = len(objective), len(rhs)
    lp.col_cost_ = objective
    lp.col_lower_ = np.zeros(len(objective))
    lp.col_upper_ = model["upper"]
    lp.row_lower_ = rhs
    lp.row_upper_ = rhs
    m, n = model["arc_count"], model["port_count"]
    lp.col_names_ = ([f"flow_{i + 1}" for i in range(m)]
                     + [f"remaining_{i + 1}" for i in range(n)]
                     + [f"shortage_{i + 1}" for i in range(len(model["clients"]))])
    lp.row_names_ = [f"balance_{i + 1}" for i in range(n)] + (["total_shortage"] if len(rhs) > n else [])
    rows, cols = np.nonzero(matrix)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.r_[0, np.cumsum(np.bincount(rows, minlength=len(rhs)))]
    lp.a_matrix_.index_ = cols.astype(np.int32)
    lp.a_matrix_.value_ = matrix[rows, cols]
    solver = highspy.Highs()
    options = {"solver": "simplex", "simplex_strategy": 1, "presolve": "on",
               "threads": 1, "time_limit": 30.0, "random_seed": seed,
               "primal_feasibility_tolerance": 1e-9,
               "dual_feasibility_tolerance": 1e-9,
               "log_to_console": False, "output_flag": log_path is not None}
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
    if log_path is not None:
        if solver.writeModel(str(log_path.with_suffix(".lp"))) != highspy.HighsStatus.kOk:
            raise RuntimeError("Не удалось сохранить модель.")
    start = perf_counter()
    run_status = solver.run()
    seconds = perf_counter() - start
    if run_status == highspy.HighsStatus.kError:
        raise RuntimeError("Ошибка HiGHS. Проверьте лог решения.")
    status = solver.getModelStatus()
    names = {highspy.HighsModelStatus.kOptimal: "optimal",
             highspy.HighsModelStatus.kInfeasible: "infeasible",
             highspy.HighsModelStatus.kUnbounded: "unbounded",
             highspy.HighsModelStatus.kTimeLimit: "time_limit"}
    result = {"status": names.get(status, solver.modelStatusToString(status)),
              "objective": None, "seconds": seconds,
              "iterations": solver.getInfo().simplex_iteration_count,
              "highs_version": solver.version()}
    if status == highspy.HighsModelStatus.kOptimal:
        solution = solver.getSolution()
        result.update(values=list(solution.col_value), row_dual=list(solution.row_dual),
                      col_dual=list(solution.col_dual), objective=solver.getObjectiveValue())
    return result


def solve_flow(data, log_path=None):
    result = solve_lp(build_model(data), data["seed"], log_path)
    if result["status"] == "optimal":
        m = len(data["arcs"])
        values = result.pop("values")
        result["flow"], result["remaining"] = values[:m], values[m:]
        result["potentials"] = [-value for value in result["row_dual"]]
        result["capacity_shadow"] = [min(0.0, value) for value in result["col_dual"][:m]]
    return result
