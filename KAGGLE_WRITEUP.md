# Seeing Quantum Kernels: an interactive tour of QSVMs, VQCs and barren plateaus

**Track 01, Quantum AI.** Interactive web app (Streamlit + three.js, PennyLane simulator).

- Live app: https://gladiators.streamlit.app/
- Code: https://github.com/theva1011/Gladiators-

## The problem

Quantum machine learning is usually taught with equations and static circuit diagrams. Beginners
hear "the data is mapped into a 2ⁿ-dimensional Hilbert space" but never see it, and rarely hear
the two catches that matter in practice: real devices only give noisy counts, and bigger
trainable circuits can stop learning. This app lets a newcomer move every knob themselves and
see each idea happen, with every picture computed by real quantum circuits.

## How it works

![Project workflow: data in, three tracks (QSVM, VQC, barren plateau), and delivery](https://raw.githubusercontent.com/theva1011/Gladiators-/main/workflow.png)

## What the learner does

1. **Same data, two ways to separate it.** A classical RBF SVM and a quantum-kernel SVM (QSVM)
   side by side on Moons or Circles, with the kernel matrix. Sliders for qubits (2 to 6), depth
   (1 to 3), **measurement shots** (exact, 1000, 100, 20) and **gate noise** (0 to 10% per gate)
   retrain the QSVM instantly.
2. **Inside one kernel value, step by step.** Pick two data points. See PennyLane's drawing of
   the real circuit, then step through it: start, encode A, run B backwards, measure. Each step
   shows a 3-D **Bloch sphere per qubit** and the **statevector** (bar height = probability, bar
   colour = phase). Arrows shrink when qubits become entangled. *Measure once* collapses the state
   to one bitstring; *Measure ×100* builds up the shot count that estimates the kernel value.
3. **Inside the quantum feature space.** A three.js animation lifts the real training points from
   their 2 features into 3 directions of the quantum feature space (kernel PCA of the real kernel).
4. **Training a variational circuit.** A 4-qubit VQC trains live, epoch by epoch. Turn two of its
   angles yourself and walk across a 3-D loss surface of real circuit evaluations.
5. **Barren plateaus.** Gradient variance against qubits (global vs local cost, log scale) and a
   3-D cost landscape that flattens from 2 to 10 qubits. Press *Play* and an optimiser ball rolls
   downhill, until there is no downhill left.
6. **What to remember.** Key takeaways, real-world context, and a 5-question quiz with feedback.

Sidebar presets jump straight to the interesting cases ("Big jump: Circles", "Real hardware: noise
+ 100 shots", "Barren plateau: 10 qubits"). A glossary defines 15 terms, and every slider has a
tooltip. Long explanations sit in expanders so the visuals lead.

## Quantum accuracy

- The kernel is the fidelity |⟨φ(A)|φ(B)⟩|², computed as the all-zeros probability of the
  compute-uncompute circuit. Tests check K(x, x) = 1, symmetry and 0 ≤ K ≤ 1.
- Bloch vectors come from each qubit's reduced density matrix, so entanglement shows honestly as
  an arrow shorter than 1, not as a cartoon.
- Phase is shown as it is: Ry and CNOT keep amplitudes real, so phases are 0 or π, and the app
  says so.
- Shots are sampled from the true probabilities (binomial). Gate noise uses a global depolarizing
  model, (1−p)^G·K + (1−(1−p)^G)/2ⁿ. The app labels it a first approximation, not a device model.
- Superposition is explicitly *not* described as a hidden 0 or 1. Gradients come from the
  parameter-shift rule. The barren-plateau demo uses plain gradient descent, because Adam would
  hide the vanishing slope.

## Findings a learner can reproduce

- Circles is not linearly separable (59% with a straight line), but a flat cut in the full quantum
  feature space reaches 94% train accuracy.
- Noise alone barely hurts the QSVM; noise **plus** few shots breaks it. Circles at 10% gate
  noise: 100% → 92% → 77% → 67% test accuracy for exact, 1000, 100 and 20 shots.
- Global-cost gradient variance falls from 0.027 at 2 qubits to 2.6e-7 at 10 qubits; a one-qubit
  cost falls far more slowly.

## Honest limits

No quantum advantage is claimed: on these toy datasets the classical SVM is just as good. The app
runs on a simulator (PennyLane `default.qubit`). The 2 data features are repeated across qubits.
The 10-qubit gradient sweep is precomputed because it is slow to run live.

## Built with

PennyLane 0.45, scikit-learn, Streamlit 1.68, three.js 0.160 and matplotlib. Built during the event
window on 14 Dec 2026, with the help of an AI coding assistant. Run locally with
`pip install -r requirements.txt` and `streamlit run app.py`.
