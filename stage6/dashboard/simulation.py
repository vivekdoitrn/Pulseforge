"""Deterministic virtual spindle. All times are simulation ticks."""
import gzip
import json
import math
import struct
from functools import lru_cache
from pathlib import Path

MODEL = Path(__file__).with_name("demo_forests.json.gz")
SCENARIOS = ("Guided cycle", "Steady cutting", "Cooling stress", "Overload", "Speed surge")
LIMIT = 0.50
WINDOW = 90


@lru_cache(maxsize=1)
def models():
    with gzip.open(MODEL, "rt", encoding="utf8") as file:
        return json.load(file)


def average(trees, values):
    total = 0
    for nodes in trees:
        node = nodes[0]
        while len(node) > 1:
            feature, threshold, left, right = node
            node = nodes[left if values[feature] <= threshold else right]
        total += node[0]
    return total / len(trees)


def score(values):
    # Match scikit-learn's float32 tree inputs.
    x = struct.unpack("5f", struct.pack("5f", *values))
    m = models()
    return average(m["rf"], x), 2 ** (-average(m["if"], x))


def sample(mode, tick):
    # Each intervention ramps up, holds and returns to the nominal profile.
    phase = tick % 45
    level = max(0, min(1, (phase - 6) / 11, (37 - phase) / 9))
    active = SCENARIOS[2 + (tick // 45) % 3] if mode == SCENARIOS[0] else mode
    heat, load, surge = (level if active == name else 0 for name in SCENARIOS[2:])
    rpm = round(1510 + 12 * math.sin(tick * 0.7) - 224 * heat - 140 * load + 1190 * surge)
    torque = round(40 + 0.9 * math.sin(tick * 1.2) + 6 * heat + 31 * load - 24.5 * surge, 1)
    gap = round(10.6 + 0.12 * math.cos(tick * 0.6) - 2.8 * heat, 2)
    wear = 94  # minutes already on the tool, held fixed in this short demonstration
    power = rpm * torque * math.pi / 30
    risk, anomaly = score([rpm, wear, gap, power, wear * torque])
    unusual = anomaly >= models()["cut"]
    state = "Warning" if risk >= LIMIT else "Watch" if unusual else "Normal"
    return dict(tick=tick, rpm=rpm, torque=torque, gap=gap, power=power,
                risk=risk, anomaly=anomaly, unusual=unusual, state=state,
                phase=active if level else SCENARIOS[1])


def advance(history, events, mode):
    previous = history[-1] if history else None
    row = sample(mode, previous["tick"] + 1 if previous else 0)
    history.append(row)
    del history[:-WINDOW]
    if not previous or (previous["state"], previous["unusual"]) != (row["state"], row["unusual"]):
        events.insert(0, row)
        del events[15:]
