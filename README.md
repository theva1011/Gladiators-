---
title: Quantum Kernels Visually
emoji: 🔬
sdk: streamlit
app_file: app.py
pinned: false
---

# Quantum-Learn-A-Thon: QSVM and Barren Plateau Tutorial

**Event:** Quantum-Learn-A-Thon, SCOPE VIT Chennai x Tech Researchers Club (sponsor: Intrino). Round 1, 14 Dec 2026.
**Track:** 01, Quantum AI.
**Problem:** build an interactive visual tutorial that demystifies Variational Quantum Circuits (VQC) or Quantum Support Vector Machines (QSVM) for binary classification.

## Plan

An interactive Streamlit app, deployed to Hugging Face Spaces. Simulator only (PennyLane `default.qubit`).

1. Classical (RBF SVM) versus quantum-kernel (QSVM) decision boundary on `make_moons` / `make_circles`.
2. Sliders for qubits and circuit depth that rebuild the quantum kernel.
3. VQC training: loss against epoch.
4. Barren plateau: gradient variance against qubit count, log axis.
5. Plain-language teaching text beside every panel.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Files

- `qkernel.py`: quantum kernel by the overlap method (forward circuit for A, adjoint for B, probability of all zeros).
- `vqc.py`: VQC classifier training and the barren-plateau tools (gradient variance, cost landscape).
- `precompute_plateau.py`: one-off sweep that writes `plateau.json` (the app reads it, nothing heavy runs live).
- `DEFENSE.md`: plain-language answers, numbers and honest limits for the judges.
- `app.py`: the Streamlit tutorial. `test_qkernel.py`: kernel self-check (`python test_qkernel.py`).

Commit history shows the build order.
