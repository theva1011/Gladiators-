# Defense cheat sheet

Plain answers for the judges. Every number below comes from this repo's own runs.

## The one-minute pitch

Classical machine learning can struggle when data is not separable by a straight cut. A quantum kernel lifts each point into a very large space (2^n dimensions for n qubits) and lets an ordinary SVM cut there. We show this side by side with a classical SVM. Then we show the catch: if you train a quantum circuit with more qubits, the slope can vanish (a barren plateau), and training stalls. The app lets you move the qubits, depth and noise yourself and watch both effects.

## Your six ideas, and what to add to each

1. **Qubit as a dial with an arrow.** Correct. Add: reading it gives 0 or 1 with probabilities set by the arrow, and real hardware must run the circuit many times (shots) and count. The app now shows both: the *Measurement* slider switches from exact probabilities to 1000, 100 or 20 shots, and the step-through has *Measure once* / *Measure ×100* buttons.
2. **Gate rotates the arrow.** Correct. We use `Ry` rotations and `CNOT` gates (CNOT links two qubits, which is what entangling means here).
3. **Angle encoding is the feature map.** Correct. Our data is scaled to the range 0 to pi first, so the value becomes the rotation angle.
4. **Forward for A, backward for B, count all-zeros.** Correct. Technically this is the squared overlap |<phi(A)|phi(B)>|^2 between two quantum states. It is a *fidelity kernel*. It is always between 0 and 1, and a point against itself is exactly 1 (our test checks this).
5. **SVM only needs similarities.** Correct. We pass the table to `SVC(kernel="precomputed")`. Because the kernel is a valid overlap, it is a legitimate SVM kernel.
6. **Barren plateau.** Correct, with two refinements to say out loud: it depends on the **cost** (a cost over all qubits suffers far more than a cost on one qubit) and on **random starting angles**. It is not only "more qubits or depth".

## What each panel shows and why

- **Panel 1, boundaries.** Left: SVM with the RBF kernel. Middle: QSVM. Right: the kernel table, sorted by class. Test accuracy is on points the model never saw (30 of 100, fixed random seed).
- **Sliders.** Qubits (2 to 6) and feature-map layers (1 to 3) rebuild the kernel. Results are cached so moving an unrelated slider does not recompute.
- **Shots and gate noise (panel 1).** *Measurement* (exact, 1000, 100, 20 shots) and *Gate noise* (0 to 10% error per gate). The exact kernel is computed once; the app then applies a global depolarizing model, value = (1-p)^G x K + (1-(1-p)^G)/2^n with G = 4 x n x depth gates, and samples Binomial(shots, value)/shots. The QSVM is retrained on that measured kernel. A caption shows how much signal is left and the noise-free accuracy for comparison. Key finding to say: noise alone barely hurts (it shrinks all values the same way), noise plus few shots breaks it. Circles, 10% noise, 100 shots: 53% test (97% noise-free).
- **Step-through of one kernel value.** Pick two training points A and B. You see PennyLane's own drawing of the real circuit, then four steps (Start, Encode A, Run B backwards, Measure) with a *Next step* button. Each step shows a three.js Bloch sphere per qubit and the statevector as bars (height = probability, colour = phase). The Bloch vectors come from each qubit's reduced density matrix, so an entangled qubit has an arrow shorter than 1 (after encoding A at the defaults they are 0.04 to 0.28). At *Measure*, each click samples one bitstring from the real probabilities, the state collapses to it (arrows snap to up/down) and the count of all-zeros gives the estimate. Default pair A = 0, B = 64 has exact K = 0.504; 101 shots gave 0.52.
- **Presets, glossary, quiz.** Sidebar presets set every slider in one click (default, Circles, real-hardware noise, 10-qubit plateau). A glossary defines 15 terms. Section 4 has key takeaways, a line on real-world use, and a 5-question quiz with instant feedback.
- **Feature-space view (under panel 1), 3-D.** An interactive three.js scene. The real training points start flat on a grid (their 2 features), then glide to their positions in 3 directions of the quantum feature space, found by kernel PCA from the same kernel table. It waits flat until you press *Play the lift*, then the button becomes *Replay the lift*. Drag to look around. It redraws when you change dataset, noise, qubits or depth. Say that the glide itself is only an animation between the two real positions: the in-between frames are not quantum states. Two numbers below compare the best straight line on the 2 features against a flat cut in the full quantum space (which is what the QSVM makes). On moons that is 86% against 94%; on circles 59% against 94%. Say that the 3D picture is only a shadow: on moons the 3 directions alone do not separate the classes (a flat plane on just those 3 scored 86%, no better than a line), so the honest comparison is the full-space number.
- **Panel 2, VQC training.** A VQC is a circuit with trainable angles. Left: the loss is drawn live, epoch by epoch, while it trains (30 epochs, 4 qubits, 1 to 3 layers); changing the layers or learning rate, or pressing the button, trains again from a new random start. Below it, two sliders turn the two ansatz angles that change the loss most. The loss over those two angles is a 3-D surface (height and colour are the loss, 12 x 12 grid of real circuit evaluations): a white ball marks where training ended, a pink ball marks your angles, and you can drag to look around. The *Loss at your angles* number is computed exactly by the circuit, not read off the grid. Right: same recipe on a different task at 2, 6 and 10 qubits. 2 qubits solves it, 6 qubits crawls for about 50 steps then drops, 10 qubits stays at about 1.0.
- **Panel 3, barren plateau.** Left: variance of one gradient over 50 random starts, log axis. Right: the cost landscape as a 3-D terrain (21 x 21 grid of real circuit evaluations, height fixed to 0..1 so the flattening shows). Press *Play* and a pink ball runs plain gradient descent on that terrain, restarting every 7 seconds (*Pause* stops it), with live *slope* and *cost* readouts. At 2 qubits it is hilly and the ball rolls (slope about 0.1); at 10 qubits it is a flat sheet, the slope reads about 1e-3 or less, and the ball barely moves.

## Numbers you can quote

- Gradient variance, global cost, 2 layers: 0.027 at 2 qubits down to 2.6e-7 at 10 qubits, roughly 10 to 25 times smaller for every 2 qubits added.
- Gradient variance, one-qubit cost, 2 layers: 0.24 down to 1e-4. It falls too, but more slowly, and the curve is noisy because 50 samples is small.
- Cost landscape range: 0.33 to 1.0 at 2 qubits, 0.998 to 1.0 at 10 qubits.
- VQC classifier on moons (4 qubits, 2 layers): about 97% test accuracy.
- Noise and shots on the QSVM (averaged over 5 seeds, 4 qubits, depth 2, 32 gates): Circles at 10% gate noise falls from 100% (exact) to 92% (1000 shots), 77% (100 shots), 67% (20 shots). Moons at 10% noise: 97%, 95%, 91%, 78%. At 1 to 3% noise nothing changes visibly.

## Honest limits (say these before they ask)

- **No quantum advantage is claimed.** On moons the classical RBF SVM is just as accurate as the QSVM. This is a teaching tool. The quantum kernel here is not better, it is different and visible.
- **Simulator only, simple noise model.** Shots are sampled faithfully, but the gate noise is a single global depolarizing model, not a model of a specific device. Real hardware errors are local, gate-specific and include readout errors. Say it is the standard first approximation.
- **2 data features are repeated across qubits** when you use more than 2. This adds circuit structure, not new information.
- **Small data.** 100 points, because a kernel table needs one circuit per pair of points (4,950 pairs for 100 points; the kernel code only computes i < j).
- **Barren-plateau sweep is precomputed** (`plateau.json`, made by `precompute_plateau.py`) because 10 qubits is too slow to run live. Settings: random angles, 50 samples per point, layers 2, 4 and 6.
- **Why not 1 layer?** With one layer the weight we measure cannot influence the measured qubit, so its gradient is exactly zero. That cannot be drawn on a log axis, so the layer choices start at 2.
- **The plateau demo uses plain gradient descent, not Adam.** Adam rescales tiny gradients and would hide the plateau. The classifier in panel 2 uses Adam.
- **The 3-D views are drawn in the browser with three.js** (loaded from a CDN, so they need internet and WebGL; without WebGL a message says so). The surfaces are real circuit results on a grid; the rolling ball in panel 3 is gradient descent on that sampled grid (smoothed between grid points), a picture of what the optimiser sees, not a re-run of the circuit.
- **The cost in the classifier** is squared error between the circuit's output (a number from -1 to 1) and the labels -1 or +1.

## Likely questions

- *What is Hilbert space?* The space quantum states live in. n qubits give 2^n dimensions. Our feature map places each point in it. The SVM then cuts there.
- *What is the parameter-shift rule?* To get a slope, run the circuit twice with one angle nudged forward and backward. The difference is the exact gradient. PennyLane does this automatically.
- *Why is the kernel diagonal 1 and why compute only i < j?* A state overlaps itself fully, and the table is symmetric, so half the circuits are unnecessary.
- *Is this a real barren plateau?* It is the standard demonstration: random starts, a layered circuit (`StronglyEntanglingLayers`), and the variance of a gradient shrinking as qubits grow. It is a demonstration, not new research.
- *Why is the Bloch arrow shorter than 1?* We take the reduced density matrix of each qubit (trace out the others). A qubit entangled with the rest is in a mixed state on its own, and its Bloch vector has length below 1. Length 1 means the qubit is not entangled with the others.
- *Why are the phases only 0 or pi?* Ry and CNOT have only real entries, so from |00..0> every amplitude stays real: its phase is 0 (positive) or pi (negative). A circuit with Rz or phase gates would show other phases. The sign still matters: it decides which amplitudes cancel when B's gates run backwards.
- *Why does the SVM survive noise without many shots?* Depolarizing noise multiplies every kernel value by the same factor and adds the same constant. The SVM's decision is barely changed by that. Shot noise is random per entry; once the values have shrunk, it swamps them.
- *Does measuring once really collapse the state?* Yes. In the app the sampled bitstring replaces the state, and the arrows jump to straight up or down. Only the counts over many shots carry the kernel value.
- *How do you avoid a barren plateau?* Use a cost on few qubits, shallow circuits, or a smarter starting point than random.
- *Are the 3-D views real or just animation?* The points and surfaces are computed by the quantum circuits (kernel PCA of the kernel table, and loss values on a grid of angles). Only the motion between positions, the camera and the rolling ball are visual. The ball follows the slope of the real sampled surface.
- *Why three.js and not matplotlib 3-D?* Judges can rotate the views and watch the optimiser move; a static 3-D plot hides depth. The flat 2-D charts are kept where a log axis or a curve reads more clearly.
- *Did you write this yourselves?* All code was written during the event window on 14 Dec 2026, and the commit history shows the order. Say plainly that an AI coding assistant helped write it, and be ready to explain every part.

## Where to look in the code

- `qkernel.py`: the feature map, the forward-and-backward circuit, the kernel table, and `measure_kernel` (noise and shots).
- `qstate.py`: statevectors after each step and each qubit's Bloch vector; `python qstate.py` runs its checks.
- `vqc.py`: the VQC classifier, gradient variance, landscape.
- `app.py`: the page and the teaching text.
- `lift.html`, `surface.html`, `bloch.html`: the three.js 3-D views; `app.py` fills in the real data.
- `.streamlit/config.toml`: the colour palette and fonts.
- `test_qkernel.py`: run `python test_qkernel.py` to show the kernel checks pass.
