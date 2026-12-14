# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Primary: hackathon judges for Quantum-Learn-A-Thon Round 1 (Track 01, Quantum AI), scoring the app in a few minutes against a rubric: quantum technical accuracy, visual clarity and storytelling, interactivity and hands-on learning, teaching impact for beginners, technical polish. They must grasp what the app shows and see it respond to their input almost immediately.

Secondary: beginner machine-learning students who know sklearn, decision boundaries and loss curves but have never seen quantum code. They use it as a hands-on tutorial.

## Product Purpose

An interactive visual tutorial that demystifies Quantum Support Vector Machines (QSVM) and Variational Quantum Circuits (VQC) for binary classification. Success: a learner can see a classical boundary next to a quantum-kernel boundary, see data lifted into a larger feature space, watch a quantum circuit train, and see a barren plateau flatten the landscape as qubits grow, all by moving controls themselves.

## Positioning

Everything on screen is computed live by real quantum-circuit simulation (PennyLane `default.qubit`), not illustrated: the kernel table, the boundaries, the training curve and the loss maps are the actual outputs. It states its own limits openly (no quantum advantage claimed, simulator only).

## Operating Context

Opened as a public web link during online judging, on a laptop browser. Judges may move a slider to its extreme straight away, so every interaction must answer within seconds. Built and submitted during a single-day event window; the GitHub commit history is reviewed.

## Capabilities and Constraints

- Streamlit app (`app.py`), deployed on Streamlit Community Cloud from GitHub `main`. Styling is limited to what Streamlit allows: theme config, custom CSS, and the styling of matplotlib figures.
- Sections, in this order: 1) classical SVM vs QSVM boundaries with qubit and depth sliders, kernel matrix, and the quantum feature-space view; 2) VQC training drawn live, retrain button, ansatz-angle explorer, and the training-stall comparison; 3) barren plateau gradient-variance sweep and cost landscape.
- All teaching text, numbers and section order must stay as they are; restyling changes look and interaction only.
- Heavy sweeps are precomputed (`plateau.json`); live computation must stay within seconds on the Cloud server.

## Brand Commitments

No team branding in the app (the team name stays off the page). The look must not fall back on generic "sci-fi quantum" clichés: neon glow, starfields, circuit-board motifs.

## Evidence on Hand

Real computed results only: accuracies, gradient variances, loss values from this repo's own runs (see `DEFENSE.md`). No invented benchmarks, users or claims.

## Product Principles

1. Show the computation, never a picture of it.
2. Every control answers within seconds.
3. Plain language beside every visual; beginners first in wording, judges first in speed.
4. State limits honestly.
