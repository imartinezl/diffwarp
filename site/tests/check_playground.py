"""Checks that the Python written by the playground makes the map that the playground draws.

Run from the root of the repository, with the library importable and `node` on the path:

    PYTHONPATH=src python site/tests/check_playground.py

For states of every family and size, it runs the code that the playground would show and compares
the map, the log-derivative and the inverse with what the JavaScript of the page computed.
"""
import json
import subprocess
import sys
from pathlib import Path

import torch

TOLERANCE = 1e-9

states = json.loads(subprocess.run(["node", str(Path(__file__).with_name("playground-states.mjs"))], check=True, capture_output=True, text=True).stdout)
worst = {"y": 0.0, "log_dydx": 0.0, "x_back": 0.0}
failed = 0
for state in states:
    scope = {}
    exec(state["code"], scope)  # the code is written by this repository (site/src/lib/playground-model.js)
    for name, key in (("y", "y"), ("log_dydx", "log"), ("x_back", "back")):
        got = scope[name]
        assert got.shape == (1, 200) and got.dtype == torch.float64, (state["name"], name, got.shape, got.dtype)
        difference = (got[0] - torch.tensor(state[key], dtype=torch.float64)).abs().max().item()
        worst[name] = max(worst[name], difference)
        if not difference <= TOLERANCE:
            failed += 1
            print("DIFFERENT: %s, %s is off by %.1e" % (state["name"], name, difference))
print("%d states. Largest differences: %s" % (len(states), ", ".join("%s %.1e" % item for item in worst.items())))
sys.exit(1 if failed else 0)
