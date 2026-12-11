import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def generate_data():
    rng = np.random.default_rng(10121)
    variable = np.round(np.array([2.1, 2.8, 4.2, 6.0]) + rng.uniform(-0.12, 0.12, 4), 2)
    running = np.round(np.array([13, 8, 5, 3]) + rng.uniform(-0.5, 0.5, 4), 2)
    startup = np.round(np.array([75, 45, 28, 12]) + rng.uniform(-2, 2, 4), 2)
    upper, lower = [90, 65, 45, 30], [25, 15, 10, 5]
    return {
        "student": {"group": 517, "N": 21, "Q": 1, "Y": 26},
        "variant": 11, "seed": 10121, "period_hours": 1,
        "demand": [80, 100, 85, 140, 180, 200, 190, 160, 145, 110, 95, 80],
        "generators": [{"id": f"Г{i + 1}", "min_power": lower[i], "max_power": upper[i],
                        "variable_cost": float(variable[i]), "running_cost": float(running[i]),
                        "startup_cost": float(startup[i]), "initial_on": 0} for i in range(4)],
        "available_power": [[power] * 12 for power in upper],
        "units": {"power": "МВт", "energy": "МВт·ч", "cost": "тыс. руб.",
                  "variable_cost": "тыс. руб./МВт·ч", "running_cost": "тыс. руб./ч"},
    }


def validate_data(data):
    generators, demand = data["generators"], np.asarray(data["demand"], dtype=float)
    if not generators or demand.ndim != 1 or demand.size == 0:
        raise ValueError("Нужны генераторы и почасовые значения спроса.")
    ids = [g["id"] for g in generators]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Имена генераторов должны быть непустыми и различаться.")
    if not np.isfinite(demand).all() or np.any(demand < 0):
        raise ValueError("Спрос должен быть конечным и неотрицательным.")
    for g in generators:
        values = [g[k] for k in ("min_power", "max_power", "variable_cost", "running_cost", "startup_cost")]
        if not np.isfinite(values).all() or min(values) < 0 or g["max_power"] <= 0:
            raise ValueError("Мощности и затраты должны быть конечными и неотрицательными.")
        if g["min_power"] > g["max_power"] or g["initial_on"] not in (0, 1):
            raise ValueError("Проверьте диапазон мощности и начальное состояние генератора.")
    available = np.asarray(data["available_power"], dtype=float)
    if available.shape != (len(generators), len(demand)) or not np.isfinite(available).all():
        raise ValueError("Таблица доступной мощности не соответствует генераторам и часам.")
    if np.any(available < 0) or np.any(available > np.array([g["max_power"] for g in generators])[:, None]):
        raise ValueError("Доступная мощность должна лежать между нулём и номинальной мощностью.")
    if not np.isfinite(data["period_hours"]) or data["period_hours"] <= 0:
        raise ValueError("Длительность периода должна быть положительной.")
    if not isinstance(data["seed"], int) or not 0 <= data["seed"] < 2**31:
        raise ValueError("Некорректный seed.")
    return data


def load_data(path):
    return validate_data(json.loads(Path(path).read_text(encoding="utf-8")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Исходные данные варианта 11 для ЛР 3")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "variant11.json")
    args = parser.parse_args()
    save_json(args.output, generate_data())
    print(f"Вариант 11, seed 10121: {args.output}")
