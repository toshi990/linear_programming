import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n", encoding="utf-8")


def generate_data(number=21, group=517, year=26):
    groups = {507: 0, 517: 1, 527: 2}
    if group not in groups or number < 1:
        raise ValueError("Нужны группа 507, 517 или 527 и положительный номер в списке.")
    q = groups[group]
    variant = 1 + (17 * number + 7 * q + year) % 20
    if variant != 11:
        raise ValueError(f"Получен вариант {variant}; программа описывает вариант 11.")
    seed = 10000 + 100 * q + number
    rng = np.random.default_rng(seed)
    routes = [("П1", "П3"), ("П1", "П4"), ("П2", "П3"), ("П2", "П4"),
              ("П3", "П4"), ("П4", "П3"), ("П3", "П5"), ("П3", "П6"),
              ("П4", "П5"), ("П4", "П6"), ("П1", "П5"), ("П2", "П6")]
    capacity = [55, 30, 30, 50, 20, 20, 35, 35, 25, 40, 15, 10]
    typical_cost = np.array([1.2, 0.6, 6, 2, 1, 1.4, 1, 4, 2.6, 1.2, 8, 9])
    costs = np.round(typical_cost + rng.uniform(-0.15, 0.15, len(routes)), 2)
    supplies = [65, 60, 0, 0, 0, 0]
    demands = [0, 0, 0, 0, 45, 50]
    return {
        "student": {"group": group, "N": number, "Q": q, "Y": year},
        "variant": variant, "seed": seed,
        "quantity_unit": "контейнеры за неделю",
        "cost_unit": "тыс. руб. за контейнер",
        "ports": [{"id": f"П{i + 1}", "supply": supplies[i], "demand": demands[i],
                   "position": [2 * (i // 2), 1.3 if i % 2 == 0 else -1.3]}
                  for i in range(6)],
        "arcs": [{"from": source, "to": target, "capacity": capacity[k],
                  "cost": float(costs[k])} for k, (source, target) in enumerate(routes)],
    }


def load_data(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ports, arcs = data["ports"], data["arcs"]
    ids = [port["id"] for port in ports]
    if len(ports) < 6 or len(set(ids)) != len(ids) or not all(isinstance(i, str) and i for i in ids):
        raise ValueError("Нужны не менее шести портов с разными непустыми именами.")
    for port in ports:
        for field in ("supply", "demand"):
            if not np.isfinite(port[field]) or port[field] < 0:
                raise ValueError("Запасы и потребности должны быть конечными неотрицательными числами.")
        if np.asarray(port["position"]).shape != (2,) or not np.isfinite(port["position"]).all():
            raise ValueError("Положение порта задаётся двумя конечными числами.")
    pairs = []
    if not arcs:
        raise ValueError("Список маршрутов пуст.")
    for arc in arcs:
        pair = (arc["from"], arc["to"])
        if any(node not in ids for node in pair) or pair[0] == pair[1] or pair in pairs:
            raise ValueError("В маршруте указан неизвестный порт, петля или повторная дуга.")
        pairs.append(pair)
        if not np.isfinite(arc["capacity"]) or arc["capacity"] < 0:
            raise ValueError("Пропускная способность должна быть конечной и неотрицательной.")
        if not np.isfinite(arc["cost"]) or arc["cost"] <= 0:
            raise ValueError("Стоимость перевозки должна быть конечной и положительной.")
    if not any(p["demand"] > 0 for p in ports):
        raise ValueError("Нужен хотя бы один порт с положительной потребностью.")
    if not isinstance(data["seed"], int) or not 0 <= data["seed"] < 2**31:
        raise ValueError("Некорректный seed.")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Данные варианта 11 для ЛР 2")
    parser.add_argument("--number", type=int, default=21)
    parser.add_argument("--group", type=int, default=517)
    parser.add_argument("--year", type=int, default=26)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "variant11.json")
    args = parser.parse_args()
    try:
        data = generate_data(args.number, args.group, args.year)
        save_json(args.output, data)
        print(f"Вариант {data['variant']}, seed {data['seed']}: {args.output}")
    except ValueError as error:
        parser.error(str(error))
