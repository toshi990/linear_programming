import csv
import os
from pathlib import Path

from data_io import save_json


def save_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_case(data, result, folder):
    folder = Path(folder)
    save_json(folder / "input.json", data)
    save_json(folder / "result.json", result)
    names = ["solution.csv", "node_balances.csv", "arc_checks.csv", "verification.json",
             "optimality.json", "potentials.csv"]
    if result["status"] != "optimal":
        for name in names:
            (folder / name).unlink(missing_ok=True)
        if result["status"] == "infeasible":
            save_json(folder / "infeasibility.json", result["cut"])
        else:
            (folder / "infeasibility.json").unlink(missing_ok=True)
        return
    (folder / "infeasibility.json").unlink(missing_ok=True)
    rows = []
    for k, arc in enumerate(data["arcs"]):
        flow, capacity = result["flow"][k], arc["capacity"]
        rows.append({"from": arc["from"], "to": arc["to"], "flow": flow, "capacity": capacity,
                     "cost_per_container": arc["cost"], "cost_thousand_rub": arc["cost"] * flow,
                     "capacity_slack": capacity - flow,
                     "utilization": flow / capacity if capacity else None,
                     "shadow_price": result["capacity_shadow"][k]})
    save_csv(folder / "solution.csv", rows)
    save_csv(folder / "node_balances.csv", result["verification"]["nodes"])
    save_csv(folder / "arc_checks.csv", result["verification"]["arcs"])
    save_json(folder / "verification.json", result["verification"])
    save_json(folder / "optimality.json", result["optimality"])
    save_csv(folder / "potentials.csv", [{"port": port["id"], "potential": value}
                                        for port, value in zip(data["ports"], result["potentials"])])


def print_case(data, result, title):
    print(f"\n{title}: {result['status']}")
    if result["status"] == "optimal":
        print(f"Минимальные затраты: {result['objective']:.3f} тыс. руб. за неделю.")
        print(f"{'Маршрут':<14}{'Поток':>10}{'Ёмкость':>12}{'Затраты, тыс. руб.':>22}")
        for arc, flow in zip(data["arcs"], result["flow"]):
            flow = 0.0 if abs(flow) < 1e-8 else flow
            name = arc["from"] + " → " + arc["to"]
            print(f"{name:<14}{flow:10.2f}{arc['capacity']:12.2f}{flow * arc['cost']:22.3f}")
        check = result["verification"]
        print(f"Проверка пройдена: баланс {check['max_balance_residual']:.2e}, "
              f"границы дуг {check['max_arc_violation']:.2e}, ошибка цели {check['objective_error']:.2e}.")
        print(f"Разрыв прямой и двойственной целей: {result['optimality']['duality_gap']:.2e}.")
    elif result["status"] == "infeasible":
        print("Допустимого плана перевозок нет.")
        cut = result.get("cut", {})
        if cut.get("infeasibility_proved"):
            print(f"Группа портов {', '.join(cut['ports'])}: чистая потребность "
                  f"{cut['net_requirement']:.2f}, входящая ёмкость {cut['incoming_capacity']:.2f}.")
            print(f"Подтверждённая нехватка пропускной способности: {cut['shortage_lower_bound']:.2f} контейнеров.")
    elif result["status"] == "unbounded":
        print("Целевая функция не ограничена. Следует проверить цены и границы потоков.")
    elif result["status"] == "time_limit":
        print("Истекло время решения; оптимальный план не подтверждён.")
    else:
        print("Расчёт завершён без подтверждённого оптимума.")


def draw_network(data, flow, title, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(path.parent.parent / ".matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(path.parent.parent / ".cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, FancyArrowPatch

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(11, 8))
    positions = {p["id"]: p["position"] for p in data["ports"]}
    for k, arc in enumerate(data["arcs"]):
        start, end = positions[arc["from"]], positions[arc["to"]]
        dx, dy = end[0] - start[0], end[1] - start[1]
        amount = None if flow is None else flow[k]
        if amount is not None and abs(amount) < 1e-8:
            amount = 0.0
        saturated = amount is not None and arc["capacity"] > 0 and abs(amount - arc["capacity"]) < 1e-7
        color = "#aa3b36" if saturated else "#285b80" if amount is not None and amount > 1e-7 else "#a4a8ac"
        radius = -0.4 if abs(dx) > 3 and start[1] > 0 else 0.4 if abs(dx) > 3 else 0.25 if dx == 0 else 0
        arrow = FancyArrowPatch(start, end, connectionstyle=f"arc3,rad={radius}", arrowstyle="-|>",
                                mutation_scale=14, color=color, linewidth=1.8,
                                linestyle="--" if arc["capacity"] == 0 else "-", shrinkA=24, shrinkB=24)
        ax.add_patch(arrow)
        if abs(dx) > 3:
            label = [(start[0] + end[0]) / 2, start[1] + (0.87 if start[1] > 0 else -0.87)]
        elif dx == 0:
            label = [start[0] + (-0.36 if dy < 0 else 0.36), (start[1] + end[1]) / 2]
        else:
            fraction = 0.32 if start[0] == 0 and dy else 0.68 if dy else 0.5
            label = [start[0] + fraction * dx, start[1] + fraction * dy]
            if dy == 0:
                label[1] += 0.17 if start[1] > 0 else -0.17
        text = f"{'—' if amount is None else f'{amount:g}'} / {arc['capacity']:g}"
        ax.text(*label, text, ha="center", va="center", fontsize=9, color=color,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    for port in data["ports"]:
        position = positions[port["id"]]
        color = "#e8f1f8" if port["supply"] else "#f9ebe5" if port["demand"] else "#f0f0f0"
        ax.add_patch(Circle(position, 0.27, facecolor=color, edgecolor="#333333", zorder=5))
        ax.text(*position, f"{port['id']}\nS={port['supply']:g}\nD={port['demand']:g}",
                ha="center", va="center", fontsize=9, zorder=6)
    ax.set(xlim=(-0.5, 4.5), ylim=(-2.55, 2.55), aspect="equal")
    heading = title + ("\nДопустимого плана нет" if flow is None else "")
    ax.set_title(heading + "\nПоток / пропускная способность, контейнеров за неделю", pad=12)
    legend = ([("#a4a8ac", "Поток не определён")] if flow is None else
              [("#285b80", "Используемый маршрут"), ("#aa3b36", "Насыщенная дуга"),
               ("#a4a8ac", "Неиспользуемый маршрут")])
    ax.legend(handles=[Line2D([0], [0], color=c, lw=2, label=t) for c, t in legend],
              loc="lower center", bbox_to_anchor=(0.5, -0.05), frameon=False, ncol=3, fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
