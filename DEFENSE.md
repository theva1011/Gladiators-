# Defense cheat sheet

Plain answers for the judges. Every number below comes from this repo's own runs.

## The one-minute pitch

Classical machine learning can struggle when data is not separable by a straight cut. A quantum kernel lifts each point into a very large space (2^n dimensions for n qubits) and lets an ordinary SVM cut there. We show this side by side with a classical SVM. Then we show the catch: if you train a quantum circuit with more qubits, the slope can vanish (a barren plateau), and training stalls. The app lets you move the qubits, depth and noise yourself and watch both effects.

## Your six ideas, and what to add to each

1. **Qubit as a dial with an arrow.** Correct. Add: reading it gives 0 or 1 with probabilities set by the arrow, and we run it many times in real hardware. In our simulator we read exact probabilities, so there is no shot noise.
2. **Gate rotates the arrow.** Correct. We use `Ry` rotations and `CNOT` gates (CNOT links two qubits, which is what entangling means here).
3. **Angle encoding is the feature map.** Correct. Our data is scaled to the range 0 to pi first, so the value becomes the rotation angle.
4. **Forward for A, backward for B, count all-zeros.** Correct. Technically this is the squared overlap |<phi(A)|phi(B)>|^2 between two quantum states. It is a *fidelity kernel*. It is always between 0 and 1, and a point against itself is exactly 1 (our test checks this).
5. **SVM only needs similarities.** Correct. We pass the table to `SVC(kernel="precomputed")`. Because the kernel is a valid overlap, it is a legitimate SVM kernel.
6. **Barren plateau.** Correct, with two refinements to say out loud: it depends on the **cost** (a cost over all qubits suffers far more than a cost on one qubit) and on **random starting angles**. It is not only "more qubits or depth".

## What each panel shows and why

- **Panel 1, boundaries.** Left: SVM with the RBF kernel. Middle: QSVM. Right: the kernel table, sorted by class. Test accuracy is on points the model never saw (30 of 100, fixed random seed).
- **Sliders.** Qubits (2 to 6) and feature-map layers (1 to 3) rebuild the kernel. Results are cached so moving an unrelated slider does not recompute.
- **Feature-space view (under panel 1).** Left: the 2-feature data. Right: the same training points in 3 directions of the quantum feature space, found by kernel PCA, with a rotate slider. Two numbers below compare the best straight line on the 2 features against a flat cut in the full quantum space (which is what the QSVM makes). On moons that is 86% against 94%; on circles 59% against 94%. Say that the 3D picture is only a shadow: on moons the 3 directions alone do not separate the classes (a flat plane on just those 3 scored 86%, no better than a line), so the honest comparison is the full-space number.
- **Panel 2, VQC training.** A VQC is a circuit with trainable angles. Left: the loss is drawn live, epoch by epoch, while it trains (30 epochs, 4 qubits, 1 to 3 layers); changing the layers or learning rate, or pressing the button, trains again from a new random start. Below it, two sliders turn the two ansatz angles that change the loss most, with a loss map and a live loss readout. Right: same recipe on a different task at 2, 6 and 10 qubits. 2 qubits solves it, 6 qubits crawls for about 50 steps then drops, 10 qubits stays at about 1.0.
- **Panel 3, barren plateau.** Left: variance of one gradient over 50 random starts, log axis. Right: a cost landscape that is hilly at 2 qubits and flat at 10.

## Numbers you can quote

- Gradient variance, global cost, 2 layers: 0.027 at 2 qubits down to 2.6e-7 at 10 qubits, roughly 10 to 25 times smaller for every 2 qubits added.
- Gradient variance, one-qubit cost, 2 layers: 0.24 down to 1e-4. It falls too, but more slowly, and the curve is noisy because 50 samples is small.
- Cost landscape range: 0.33 to 1.0 at 2 qubits, 0.998 to 1.0 at 10 qubits.
- VQC classifier on moons (4 qubits, 2 layers): about 97% test accuracy.

## Honest limits (say these before they ask)

- **No quantum advantage is claimed.** On moons the classical RBF SVM is just as accurate as the QSVM. This is a teaching tool. The quantum kernel here is not better, it is different and visible.
- **Simulator only.** Real hardware has noise and shot noise. A simulator cannot show that.
- **2 data features are repeated across qubits** when you use more than 2. This adds circuit structure, not new information.
- **Small data.** 100 points, because a kernel table needs one circuit per pair of points (4,950 pairs for 100 points; the kernel code only computes i < j).
- **Barren-plateau sweep is precomputed** (`plateau.json`, made by `precompute_plateau.py`) because 10 qubits is too slow to run live. Settings: random angles, 50 samples per point, layers 2, 4 and 6.
- **Why not 1 layer?** With one layer the weight we measure cannot influence the measured qubit, so its gradient is exactly zero. That cannot be drawn on a log axis, so the layer choices start at 2.
- **The plateau demo uses plain gradient descent, not Adam.** Adam rescales tiny gradients and would hide the plateau. The classifier in panel 2 uses Adam.
- **The cost in the classifier** is squared error between the circuit's output (a number from -1 to 1) and the labels -1 or +1.

## Likely questions

- *What is Hilbert space?* The space quantum states live in. n qubits give 2^n dimensions. Our feature map places each point in it. The SVM then cuts there.
- *What is the parameter-shift rule?* To get a slope, run the circuit twice with one angle nudged forward and backward. The difference is the exact gradient. PennyLane does this automatically.
- *Why is the kernel diagonal 1 and why compute only i < j?* A state overlaps itself fully, and the table is symmetric, so half the circuits are unnecessary.
- *Is this a real barren plateau?* It is the standard demonstration: random starts, a layered circuit (`StronglyEntanglingLayers`), and the variance of a gradient shrinking as qubits grow. It is a demonstration, not new research.
- *How do you avoid a barren plateau?* Use a cost on few qubits, shallow circuits, or a smarter starting point than random.
- *Did you write this yourselves?* All code was written during the event window on 14 Dec 2026, and the commit history shows the order. Say plainly that an AI coding assistant helped write it, and be ready to explain every part.

## Where to look in the code

- `qkernel.py`: the feature map, the forward-and-backward circuit, the kernel table.
- `vqc.py`: the VQC classifier, gradient variance, landscape.
- `app.py`: the page and the teaching text.
- `test_qkernel.py`: run `python test_qkernel.py` to show the kernel checks pass.
