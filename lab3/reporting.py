import csv
import os
from pathlib import Path

import numpy as np

if __package__:
    from .data_io import ROOT, save_json
else:
    from data_io import ROOT, save_json


def save_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plan_rows(data, result):
    return [{"hour": t + 1, "generator": g["id"], "power_MW": result["power"][i][t],
             "on": result["on"][i][t], "startup": result["startup"][i][t],
             "available_MW": data["available_power"][i][t], "min_MW": g["min_power"]}
            for t in range(len(data["demand"])) for i, g in enumerate(data["generators"])]


def save_case(data, result, folder):
    folder = Path(folder)
    save_json(folder / "input.json", data)
    save_json(folder / "result.json", result)
    if result["has_solution"]:
        save_csv(folder / "solution.csv", plan_rows(data, result))
        save_json(folder / "verification.json", result["verification"])
        save_csv(folder / "hourly_balance.csv", [
            {"hour": t + 1, "demand_MW": d,
             "generation_MW": sum(p[t] for p in result["power"]),
             "on_generators": ", ".join(g["id"] for i, g in enumerate(data["generators"]) if result["on"][i][t] > 0.5),
             "startups": sum(y[t] for y in result["startup"])} for t, d in enumerate(data["demand"])])
    if "capacity_certificate" in result:
        save_json(folder / "infeasibility.json", result["capacity_certificate"])


def print_case(data, result, title):
    print(f"\n{title}: {result['status']}; время {result['seconds']:.5f} с.", flush=True)
    if result["has_solution"]:
        print(f"Затраты: {result['objective']:.3f} тыс. руб.; узлов: {result.get('nodes')}; "
              f"зазор решателя: {result.get('solver_gap')}.")
        print("Час | Спрос | Выработка | Включённые генераторы")
        for t, d in enumerate(data["demand"]):
            active = ", ".join(g["id"] for i, g in enumerate(data["generators"]) if result["on"][i][t] > 0.5)
            print(f"{t + 1:>3} | {d:>5g} | {sum(p[t] for p in result['power']):>9.3f} | {active}")
        print(f"Независимая проверка: {'пройдена' if result['verification']['passed'] else 'ошибка'}.")
    elif result["status"] == "infeasible":
        print("Выполнить все ограничения одновременно невозможно.")
        for row in result["capacity_certificate"]["hours"]:
            if row["shortfall"] > 0:
                print(f"Час {row['hour']}: спрос {row['demand']:g} МВт, "
                      f"доступно {row['available_power']:g} МВт, не хватает {row['shortfall']:g} МВт.")
    elif result["status"] == "time_limit":
        print("Достигнут лимит времени; оптимальность не доказана.")


def pyplot():
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def draw_plan(data, result, title, path):
    plt = pyplot()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    hours = np.arange(1, len(data["demand"]) + 1)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.8), constrained_layout=True,
                             gridspec_kw={"height_ratios": [2.0, 1.0]})
    colors = ["#2563eb", "#14b8a6", "#f59e0b", "#e879a3"]
    if result["has_solution"]:
        axes[0].stackplot(hours, result["power"], labels=[g["id"] for g in data["generators"]], colors=colors, alpha=0.85)
        axes[0].plot(hours, data["demand"], "ko--", label="Спрос", linewidth=1.3, markersize=3)
        axes[1].imshow(result["on"], aspect="auto", vmin=0, vmax=1, cmap="Blues",
                       extent=[0.5, len(hours) + 0.5, len(data["generators"]) + 0.5, 0.5])
        for i, row in enumerate(result["startup"]):
            for t, value in enumerate(row):
                if value > 0.5:
                    axes[1].text(t + 1, i + 1, "П", ha="center", va="center", color="white", fontsize=10)
        axes[1].set_yticks(range(1, len(data["generators"]) + 1), [g["id"] for g in data["generators"]])
        axes[1].set_title("Состояние: синий — включён, белый — выключен; П — пуск", fontsize=10)
    else:
        capacity = np.asarray(data["available_power"]).sum(axis=0)
        axes[0].plot(hours, data["demand"], "o-", color="#dc2626", label="Спрос")
        axes[0].plot(hours, capacity, "s--", color="#2563eb", label="Доступная мощность")
        axes[0].fill_between(hours, capacity, data["demand"], where=np.asarray(data["demand"]) > capacity,
                             color="#fecaca", alpha=0.8)
        axes[1].axis("off")
        axes[1].text(0.5, 0.5, "Допустимого плана нет: спрос превышает доступную мощность.",
                     transform=axes[1].transAxes, ha="center", va="center", fontsize=11, wrap=True)
    axes[0].set_ylabel("Мощность, МВт")
    axes[0].set_title(title)
    axes[0].legend(ncol=5, loc="upper left", fontsize=9)
    axes[0].grid(alpha=0.2)
    for ax in axes:
        ax.set_xticks(hours)
        ax.set_xlabel("Час")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def draw_benchmark(rows, path, repetitions=3):
    plt = pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    for formulation, label, color in [("tight", "Индивидуальные M", "#2563eb"), ("common", "Общее большое M", "#ea580c")]:
        selected = [r for r in rows if r["formulation"] == formulation]
        x = [r["generators"] for r in selected]
        for ax, field in zip(axes, ["median_seconds", "integrality_gap_percent", "maximum_final_solver_gap_percent"]):
            ax.plot(x, [np.nan if r[field] is None else r[field] for r in selected], "o-", color=color, label=label)
            ax.set_xticks(x)
            ax.set_xlabel("Число генераторов")
            ax.grid(alpha=0.25)
    for ax, title, ylabel in zip(axes, ["Время решения MILP", "Зазор LP-релаксации", "Конечный зазор решателя"],
                                 [f"Медиана {repetitions} запусков, с", "% от оптимума MILP", "%"]):
        ax.set_title(title)
        ax.set_ylabel(ylabel)
    axes[0].legend(fontsize=8)
    gaps = [r["maximum_final_solver_gap_percent"] for r in rows if r["maximum_final_solver_gap_percent"] is not None]
    axes[2].set_ylim(0, max(1, max(gaps, default=0) * 1.1))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
