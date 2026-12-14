"""Run once: `python precompute_plateau.py`. Writes plateau.json, which the app reads."""
import json
import time

from vqc import gradient_variance, train_global_cost

QUBITS = [2, 4, 6, 8, 10]
LAYERS = [2, 4, 6]  # 1 layer is skipped: with one layer, qubit 0's weights cannot reach the measured qubit, gradient is exactly 0
out = {"qubits": QUBITS, "layers": LAYERS, "variance": {}, "training": {}}

for kind in ("local", "global"):
    out["variance"][kind] = {}
    for L in LAYERS:
        t = time.time()
        out["variance"][kind][str(L)] = [gradient_variance(n, L, kind) for n in QUBITS]
        print(kind, L, out["variance"][kind][str(L)], f"{time.time() - t:.0f}s", flush=True)

for n in (2, 6, 10):
    t = time.time()
    out["training"][str(n)] = train_global_cost(n)
    print("train", n, out["training"][str(n)][::10], f"{time.time() - t:.0f}s", flush=True)

with open("plateau.json", "w") as f:
    json.dump(out, f)
