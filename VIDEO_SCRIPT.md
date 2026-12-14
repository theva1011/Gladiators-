# Video script: "Seeing Quantum Kernels" (target 4:30, hard limit 5:00)

About 600 spoken words. Record the screen at 1440 px wide on https://gladiators.streamlit.app/ .
Open the app and let it finish loading *before* recording (first load takes about 30 s).
SAY = what to say. SCREEN = what to do while saying it.

---

## 0:00 to 0:20 — Hook

**SAY:** Quantum machine learning promises to map data into a space with millions of dimensions.
But what does that actually look like? And what goes wrong on real hardware? We built an app where
you can see it, and break it, yourself.

**SCREEN:** Title of the app, then scroll slowly past the "What you will learn" box.

## 0:20 to 0:45 — What it is

**SAY:** This is an interactive tour of the Quantum Support Vector Machine, built with PennyLane,
Streamlit and three.js. Every picture is computed by real quantum circuits on a simulator. It has
three parts: quantum kernels, training a quantum circuit, and barren plateaus, where training dies.

**SCREEN:** Point at the presets in the sidebar, then the section headers.

## 0:45 to 1:25 — Section 1: classical vs quantum

**SAY:** Here are two classifiers on the same data. On the left, a normal SVM. In the middle, the
same SVM, but its similarity scores come from a quantum circuit. On the right, the table of those
scores: bright blocks mean points of the same class look alike to the circuit. Let me add qubits
and depth... the boundary bends more. More qubits give a bigger space, two to the n dimensions,
but bigger is not always better.

**SCREEN:** Drag *Number of qubits* 4 → 6, *depth* 2 → 3. Then press the preset *Big jump: Circles*.

## 1:25 to 2:30 — Step-through: one kernel value (the core)

**SAY:** So where does one similarity number come from? Pick two points, A and B. This is the real
circuit: rotation gates load A's numbers, CNOT gates entangle neighbouring qubits, then the same
gates run backwards with B's numbers.

Step one: every qubit starts at zero, all arrows point up. Step two: encode A. The arrows tilt,
that's superposition, and they get shorter. A shorter arrow means the qubit is entangled with the
others, so it has no state of its own. The bars show the statevector: the chance of each bitstring,
and the colour shows the phase. Step three: run B backwards. If A and B were the same point,
everything would undo back to all zeros. The chance left at all zeros is the kernel value.

Step four: measure. A measurement collapses the qubits to one random bitstring: the arrows snap up
or down. One shot tells us almost nothing, so we measure a hundred times and count. Here, about
half the shots read all zeros, and the exact answer is 0.50.

**SCREEN:** Press *Start here (default)* first. Scroll to "Inside one kernel value". Point at the
circuit drawing. Press *Next step* three times, pausing on each. At step 4 press *Measure once*
twice, then *Measure ×100*.

## 2:30 to 3:05 — Real hardware: shots and noise

**SAY:** A real quantum computer can only count shots, and its gates make errors. Watch: with
noise alone the classifier survives, because noise shrinks every value the same way. But add
noise and only a hundred shots, and the boundary falls apart. Accuracy drops from 97 to about 53
percent. That's one reason today's devices don't beat classical computers yet.

**SCREEN:** Scroll up. Drag *Gate noise* to 0.10 (boundary holds). Then press preset
*Real hardware: noise + 100 shots* and point at the broken boundary and the accuracy card.

## 3:05 to 3:30 — Feature-space lift

**SAY:** Here's that big space. Press play: the real training points rise off the page into three
directions of the quantum feature space. It's only a shadow of the full space, so we also show the
real test: a straight line on the page, against a flat cut in the full quantum space.

**SCREEN:** Press *Play the lift*, drag to rotate, point at the two metric cards.

## 3:30 to 4:15 — Training and barren plateaus

**SAY:** Now we train a quantum circuit, like a tiny neural network, and the loss falls live. You
can turn two of its knobs and walk across the real loss surface. But give the same recipe more
qubits and it stalls. Here's why: as qubits grow, the slope of the landscape shrinks
exponentially. Two qubits: hills and valleys, and the ball rolls downhill. Ten qubits: a flat
sheet. Nowhere to roll. That's a barren plateau. Local costs and shallow circuits help avoid it.

**SCREEN:** Section 2: show the live loss, move *Angle 1*. Section 3: press *Play* on the
landscape at 2 qubits, then press preset *Barren plateau: 10 qubits* and press *Play* again.

## 4:15 to 4:40 — Wrap-up

**SAY:** Every chart is computed by real circuits, the maths is tested, and we're honest about the
limits: no quantum advantage is claimed on toy data. Learners finish with a glossary, key
takeaways and a quick quiz. We built it with the help of an AI coding assistant and checked every
number ourselves. Try it at gladiators dot streamlit dot app.

**SCREEN:** Open the Glossary briefly, scroll to section 4, answer quiz question 2 to show the
green feedback, end on the app URL.

---

## Recording tips

- Rehearse once with a timer; if you pass 4:45, cut the lift (3:05 to 3:30) first.
- Press *Start here (default)* before recording so every slider starts from the defaults.
- Zoom the browser to 110% so text is readable in the video.
- Upload to YouTube as Unlisted (or Public, if the rules require it) and check that the length is under 5:00.
