import importlib
import io
import json
import sys
from pathlib import Path

# Streamlit Cloud reruns app.py after a git pull but keeps the old copies of our own modules in
# memory, so a new function in them raises ImportError until a reboot. Reload them each run.
for _mod in ("qkernel", "qstate", "vqc"):
    if _mod in sys.modules:
        importlib.reload(sys.modules[_mod])

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np
import pennylane as qml
import streamlit as st
from sklearn.datasets import make_circles, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from qkernel import gate_count, kernel_matrix, make_circuit, measure_kernel, tile_features
from qstate import basis_state, bloch_vectors, stage_states
from vqc import cost_at, cost_surface, landscape, top_knobs, train_classifier

GRID = 20  # 30 looked the same but cost 2.5x more circuits
EPOCHS = 30  # the loss flattens by about epoch 15
V_QUBITS = 4  # the VQC panel has its own fixed size, so the qubit slider above does not retrain it
LIM = (-0.3, np.pi + 0.3)
# Vibrant Sunset palette
PLUM, MAGENTA, ORCHID, BLUSH, INK = "#4D3A4D", "#BE5CA9", "#D59CC5", "#EADADA", "#2E222E"
COLORS = [PLUM, MAGENTA]  # class 0, class 1
SUNSET = LinearSegmentedColormap.from_list("sunset", [PLUM, MAGENTA, ORCHID, "#FBF4F7"])  # dark = low

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": "#D9C2CC", "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": PLUM, "axes.labelsize": 9, "legend.frameon": False,
})

st.set_page_config(page_title="Quantum kernels, visually", layout="wide")
st.markdown(f"""<style>
h1, h2, h3 {{ color: {PLUM}; letter-spacing: -0.02em; }}
[data-testid="stMetric"] {{
  background: #fff; border: 1px solid #D9C2CC; border-radius: 14px; padding: 14px 18px;
  box-shadow: 0 1px 2px rgba(77,58,77,.06), 0 10px 24px -14px rgba(77,58,77,.28);
}}
[data-testid="stMetricValue"] {{ font-family: "JetBrains Mono", monospace; color: {PLUM}; }}
[data-testid="stImage"] img {{ border-radius: 12px; border: 1px solid #D9C2CC; }}
.stButton button {{ background: {PLUM}; color: #fff; border: 0; font-weight: 600; transition: background .2s; }}
.stButton button:hover {{ background: #9A4489; color: #fff; }}
.stButton button:focus-visible {{ outline: 3px solid {ORCHID}; outline-offset: 2px; }}
[data-testid="stSidebar"] {{ background: #F6EEEE; border-right: 1px solid #D9C2CC; }}
::selection {{ background: {ORCHID}; color: {INK}; }}
</style>""", unsafe_allow_html=True)


# ---------- data and models ----------
def load_data(dataset, noise):
    if dataset == "Moons":
        X, y = make_moons(n_samples=100, noise=noise, random_state=0)
    else:
        X, y = make_circles(n_samples=100, noise=noise, factor=0.5, random_state=0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    sc = MinMaxScaler((0, np.pi)).fit(Xtr)  # data values become rotation angles
    return sc.transform(Xtr), sc.transform(Xte), ytr, yte


@st.cache_data(show_spinner="Running quantum circuits (cached after the first run)...")
def exact_kernels(dataset, noise, n_qubits, depth):
    Xtr, Xte, ytr, yte = load_data(dataset, noise)
    xx, yy = np.meshgrid(np.linspace(*LIM, GRID), np.linspace(*LIM, GRID))
    grid = np.c_[xx.ravel(), yy.ravel()]

    rbf = SVC(kernel="rbf").fit(Xtr, ytr)
    Ktr = kernel_matrix(Xtr, n_qubits=n_qubits, depth=depth)
    Kte = kernel_matrix(Xte, Xtr, n_qubits=n_qubits, depth=depth)
    Kgrid = kernel_matrix(grid, Xtr, n_qubits=n_qubits, depth=depth)
    exact = SVC(kernel="precomputed").fit(Ktr, ytr)
    return dict(
        Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, xx=xx, yy=yy, Ktr=Ktr, Kte=Kte, Kgrid=Kgrid,
        Z_rbf=rbf.decision_function(grid).reshape(xx.shape),
        acc_rbf=(rbf.score(Xte, yte), rbf.score(Xtr, ytr)),
        acc_exact=exact.score(Kte, yte),
    )


@st.cache_data
def fit_all(dataset, noise, n_qubits, depth, p_noise=0.0, shots=None):
    """The QSVM trained on the kernel a device would report: gate noise and finite shots applied."""
    r = dict(exact_kernels(dataset, noise, n_qubits, depth))
    m = dict(n_qubits=n_qubits, depth=depth, p_noise=p_noise, shots=shots)
    Ktr = measure_kernel(r["Ktr"], seed=0, symmetric=True, **m)
    Kte = measure_kernel(r["Kte"], seed=1, **m)
    Kgrid = measure_kernel(r["Kgrid"], seed=2, **m)
    qsvm = SVC(kernel="precomputed").fit(Ktr, r["ytr"])
    r.update(Ktr=Ktr, Z_q=qsvm.decision_function(Kgrid).reshape(r["xx"].shape),
             acc_q=(qsvm.score(Kte, r["yte"]), qsvm.score(Ktr, r["ytr"])))
    return r


def boundary_plot(r, Z, title):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.contourf(r["xx"], r["yy"], Z, levels=[-1e9, 0, 1e9], colors=["#EAE0EA", "#F8E2F2"])  # light tints of the class colours
    ax.contour(r["xx"], r["yy"], Z, levels=[0], colors=INK, linewidths=1.5)
    for c in (0, 1):
        ax.scatter(*r["Xtr"][r["ytr"] == c].T, c=COLORS[c], s=28, label=f"class {c} (train)")
        ax.scatter(*r["Xte"][r["yte"] == c].T, c=COLORS[c], s=44, marker="^", edgecolors="white", linewidths=0.8,
                   label=f"class {c} (test)")
    ax.set(title=title, xlim=LIM, ylim=LIM, xticks=[], yticks=[])
    ax.legend(fontsize=6, loc="lower right")
    return fig


def kernel_heatmap(r):
    order = np.argsort(r["ytr"])
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    im = ax.imshow(r["Ktr"][np.ix_(order, order)], cmap=SUNSET, vmin=0, vmax=1)
    ax.set(title="Quantum kernel matrix (points sorted by class)", xticks=[], yticks=[])
    fig.colorbar(im, ax=ax, fraction=0.046, label="similarity (0 to 1)")
    return fig


def kernel_pca(K, k=3):
    """Top-k directions of the quantum kernel (kernel PCA): a 3-D shadow of the 2^n-dimensional space."""
    n = len(K)
    H = np.eye(n) - 1 / n  # centre the kernel
    w, v = np.linalg.eigh(H @ K @ H)
    top = np.argsort(w)[::-1][:k]
    return v[:, top] * np.sqrt(np.maximum(w[top], 0))


LIFT_HTML = Path(__file__).with_name("lift.html").read_text(encoding="utf-8")
SURFACE_HTML = Path(__file__).with_name("surface.html").read_text(encoding="utf-8")


def surface_view(Z, lo, hi, title, scene_id, star=None, you=None, ball=False, alt=""):
    """three.js surface of a loss grid Z[angle2, angle1] over 0..2pi; height and colour are the loss."""
    data = dict(Z=np.asarray(Z).round(5).tolist(), lo=lo, hi=hi, title=title, id=scene_id,
                star=star, you=you, ball=ball)
    st.iframe(SURFACE_HTML.replace("__DATA__", json.dumps(data)), height=430, alt=alt)


def lift_view(r, P):
    """three.js: the real training points start flat (2 features), then move to their kernel-PCA coordinates."""
    flat = (r["Xtr"] - np.pi / 2) / (np.pi / 2) * 1.6
    lifted = P / (np.abs(P).max() + 1e-9) * 1.6
    data = dict(flat=flat.round(4).tolist(), lifted=lifted.round(4).tolist(), y=r["ytr"].tolist(),
                colors=COLORS)
    st.iframe(LIFT_HTML.replace("__DATA__", json.dumps(data)), height=470,
              alt="3-D view: training points lifted from 2 features into the quantum feature space")


BLOCH_HTML = Path(__file__).with_name("bloch.html").read_text(encoding="utf-8")


def bloch_view(vecs, title):
    """three.js: one Bloch sphere per qubit; arrows glide from the last state shown to this one."""
    data = dict(vecs=np.round(vecs, 4).tolist(), title=title)
    st.iframe(BLOCH_HTML.replace("__DATA__", json.dumps(data)), height=340,
              alt=f"Bloch spheres, one per qubit: {title}")


def amp_fig(psi, n):
    """Probability of each bitstring (bar height) and the phase of its amplitude (bar colour)."""
    prob = np.abs(psi) ** 2
    phase_pi = np.abs(np.angle(np.where(prob > 1e-12, psi, 1))) > np.pi / 2
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    ax.bar(range(len(psi)), prob, color=np.where(phase_pi, PLUM, MAGENTA), width=0.8)
    ticks = range(0, len(psi), max(1, len(psi) // 16))
    ax.set_xticks(list(ticks), [format(i, f"0{n}b") for i in ticks], rotation=90 if n > 3 else 0,
                  fontsize=7, fontfamily="monospace")
    ax.set(ylim=(0, 1.02), ylabel="probability", title="Statevector: one bar per bitstring")
    ax.legend(handles=[Patch(color=MAGENTA, label="phase 0 (+)"), Patch(color=PLUM, label="phase π (−)")],
              fontsize=7, loc="upper right")
    fig.tight_layout()
    return fig


@st.cache_data
def circuit_png(n_qubits, depth, xa, xb):
    """PennyLane's own drawing of the kernel circuit for points A and B."""
    a, b = tile_features(np.array([xa]), n_qubits)[0], tile_features(np.array([xb]), n_qubits)[0]
    fig, _ = qml.draw_mpl(make_circuit(n_qubits, depth), level="device", decimals=1,
                          style="black_white")(a, b)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


@st.cache_data
def get_stages(dataset, noise, ia, ib, n_qubits, depth):
    Xtr = load_data(dataset, noise)[0]
    return stage_states(Xtr[ia:ia + 1], Xtr[ib:ib + 1], n_qubits, depth)


def loss_fig(losses, epochs=EPOCHS):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(range(1, len(losses) + 1), losses, color=COLORS[1], lw=2)
    ax.set(xlabel="epoch", ylabel="loss (squared error)", xlim=(1, epochs), ylim=(0, max(1.2, losses[0] * 1.05)))
    return fig


# ---------- page ----------
DEFAULTS = dict(dataset="Moons", noise=0.15, nq=4, depth=2, shots="exact", pnoise=0.0, land_q=2,
                pa=0, pb=64)  # a same-class pair with K about 0.5 at the defaults
PRESETS = {
    "Start here (default)": {},
    "Big jump: Circles": dict(dataset="Circles"),
    "Real hardware: noise + 100 shots": dict(dataset="Circles", shots="100", pnoise=0.1),
    "Barren plateau: 10 qubits": dict(land_q=10),
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def apply_preset(name):
    st.session_state.update({**DEFAULTS, **PRESETS[name]})


GLOSSARY = """
**Qubit**: the quantum bit. Its state is a combination α|0⟩ + β|1⟩ of both answers.

**Amplitude, phase**: α and β are complex numbers called amplitudes. The chance of reading 0 is |α|²;
the angle of α is its *phase*. Phase changes no single reading, but it decides how amplitudes add up
or cancel when gates combine them (interference).

**Superposition**: a state with amplitude on more than one answer. It is *not* a hidden 0 or 1 we
simply do not know yet: amplitudes can cancel, coin probabilities cannot.

**Statevector**: the list of all 2ⁿ amplitudes of n qubits, one per bitstring.

**Bloch sphere**: a picture of one qubit. Up is |0⟩, down is |1⟩, the equator is an even mix; the
direction around the equator is the phase.

**Entanglement**: qubits whose joint state cannot be split into one state per qubit. On a Bloch
sphere an entangled qubit's arrow is shorter than 1.

**Measurement, collapse**: reading a qubit gives 0 or 1 at random with those chances, and the state
becomes that answer. You cannot read the amplitudes directly.

**Shot**: one run of the circuit ending in one measurement. Probabilities are estimated by counting
many shots.

**Hilbert space**: the space the statevector lives in: 2ⁿ dimensions for n qubits.

**Feature map**: the circuit that turns data into a quantum state (here: Ry rotations + CNOTs).

**Kernel**: a similarity score between two data points. An SVM only needs these scores.

**Ansatz**: a circuit with trainable angles, the quantum "model".

**Gradient**: the slope of the loss; training follows it downhill.

**Barren plateau**: a loss landscape so flat that the gradient is almost zero everywhere.

**Depolarizing noise**: an error that, with some chance, scrambles the qubits into pure randomness.
"""

with st.sidebar:
    st.markdown("**Try a preset**")
    for name in PRESETS:
        st.button(name, on_click=apply_preset, args=(name,), width="stretch")
    dataset = st.radio("Dataset", ["Moons", "Circles"], key="dataset",
                       help="Two toy datasets with 2 features each. Circles cannot be split by a straight line.")
    noise = st.slider("Noise", 0.05, 0.4, step=0.05, key="noise",
                      help="How messy the data points are. This is noise in the *data*, not quantum noise.")
    with st.expander("Glossary"):
        st.markdown(GLOSSARY)

st.title("Seeing quantum kernels: classical vs quantum boundaries")
st.write("A beginner's tour of the Quantum Support Vector Machine (QSVM). "
         "Everything runs on a quantum simulator, no real quantum hardware.")
with st.container(border=True):
    st.markdown("""
**What you will learn** (about 10 minutes, no physics needed; terms are in the *Glossary* in the sidebar)

1. How a quantum circuit turns two data points into one similarity number, gate by gate.
2. Why that number helps a classifier, and what shots and hardware noise do to it.
3. Why bigger quantum circuits can stop learning (barren plateaus).
""")

# Panel 1 + 2
st.header("1. Same data, two ways to separate it")
c1, c2 = st.columns(2)
n_qubits = c1.slider("Number of qubits", 2, 6, key="nq",
                     help="Qubits in the feature-map circuit. n qubits give a 2ⁿ-dimensional state.")
depth = c2.slider("Circuit depth (feature-map layers)", 1, 3, key="depth",
                  help="How many times the encode-and-entangle block repeats.")
c3, c4 = st.columns(2)
shots_s = c3.select_slider("Measurement", ["exact", "1000", "100", "20"], key="shots",
                           help="*exact*: read the probability directly (only a simulator can). A number: run "
                                "the circuit that many times and count, as real hardware must.")
p_noise = c4.slider("Gate noise (error chance per gate)", 0.0, 0.10, step=0.01, key="pnoise",
                    help="Depolarizing noise: each gate fails with this chance and scrambles the qubits.")
shots = None if shots_s == "exact" else int(shots_s)
r = fit_all(dataset, noise, n_qubits, depth, p_noise, shots)

left, mid, right = st.columns(3)
with left:
    st.pyplot(boundary_plot(r, r["Z_rbf"], "Classical SVM (RBF kernel)"))
    st.metric("Test accuracy", f"{r['acc_rbf'][0]:.0%}", f"train {r['acc_rbf'][1]:.0%}", delta_color="off")
with mid:
    st.pyplot(boundary_plot(r, r["Z_q"], f"QSVM ({n_qubits} qubits, depth {depth})"))
    st.metric("Test accuracy", f"{r['acc_q'][0]:.0%}", f"train {r['acc_q'][1]:.0%}", delta_color="off")
with right:
    st.pyplot(kernel_heatmap(r))
    if shots or p_noise:
        G = gate_count(n_qubits, depth)
        st.caption(f"Measured as a device would: {shots or 'exact'} shots, {p_noise:.0%} error per gate. "
                   f"{G} gates leave {(1 - p_noise) ** G:.0%} of the signal; the rest is pulled towards "
                   f"1/2^{n_qubits} = {1 / 2 ** n_qubits:.3f}. Noise-free test accuracy: {r['acc_exact']:.0%}.")

with st.expander("Shots and noise: what real hardware does to the kernel"):
    st.markdown(f"""
A real quantum computer cannot show you the probability of reading all zeros. Each run ends in a
**measurement**, and the measurement **collapses** the qubits to one bitstring. So the device runs the
circuit many times (*shots*) and counts how often it got all zeros. With 100 shots each kernel value
is only accurate to about ±0.05.

**Gate noise** is modelled as *depolarizing* noise: each gate works with chance 1 − p, otherwise it
scrambles the qubits into the fully random state, where all-zeros has chance 1/2ⁿ. After G gates the
measured value is (1 − p)^G × K + (1 − (1 − p)^G) / 2ⁿ. Your circuit has
G = {gate_count(n_qubits, depth)} gates (forward and backward).

**Try this:** the SVM copes well with noise alone, because noise shrinks every value the same way.
What breaks it is noise *and* few shots together: the shrunken values become tiny and the counting
error swamps them. Choose *Circles*, 10% noise and 20 shots, and watch the boundary fall apart.
This is a simple global noise model; real devices have messier, gate-specific errors.
""")

st.markdown(f"""
**What you are looking at**

- **Left:** a normal SVM. It draws the boundary using the *RBF kernel*, a standard formula
  for "how similar are two points".
- **Middle:** the same SVM, but the similarity numbers come from a **quantum circuit**.
  Triangles are test points the model never saw; accuracy is measured on them.
- **Right:** the table of every pair's similarity. Bright means "very similar". If the data is
  well separated you see bright blocks along the diagonal: points of the same class look alike
  to the quantum circuit.

**Try this:** drag *depth* and *qubits*. More layers and qubits make the circuit more
expressive, so the boundary bends more. Notice that bigger is not always better.
Also switch to *Circles* in the sidebar and raise the noise.
""")
st.caption("Note: your 2 data features are repeated across qubits when you use more than 2 qubits.")

with st.expander("How a quantum kernel works, in four steps", expanded=True):
    st.markdown(f"""
1. Each data value becomes a rotation angle on a qubit. This is called a *feature map*.
2. Run the circuit forward for point A, then backward for point B.
3. If A and B are similar, the qubits return to the all-zeros state. The chance of reading
   all zeros is the kernel value (1.0 means identical, near 0 means very different).
4. Hand that table of numbers to an ordinary SVM. That is the whole QSVM.

**Why "higher-dimensional space"?** {n_qubits} qubits live in a space with 2^{n_qubits} =
**{2 ** n_qubits} dimensions** (the *Hilbert space*), while your data has only 2 features. The
feature map lifts each point into that big space, where a straight cut can separate
shapes that no straight line separates on the flat page.

Steps 1 to 3 are worked through below, one gate block at a time.
""")

# ---------- step-through: one kernel value ----------
STEPS = ["1. Start", "2. Encode A", "3. Run B backwards", "4. Measure"]
STEP_TEXT = [
    "Every qubit starts in |0⟩: all arrows point up, and the statevector is one bar at 00…0 with probability 1.",
    "The feature map turns A's two numbers into Ry rotations and links neighbours with CNOTs. The arrows tilt "
    "(superposition) and get shorter: a short arrow means that qubit is entangled with the others, so it has no "
    "state of its own. The probability now spreads over many bitstrings.",
    "Now B's gates run in reverse. If B were the same point as A, every gate would undo and the state would return "
    "exactly to 00…0. The more different B is, the more probability is left outside 00…0. That leftover decides "
    "the kernel value.",
    "Measuring gives one bitstring, and the state collapses to it: every arrow snaps straight up (0) or down (1). "
    "One shot says almost nothing, so we repeat and count. Kernel value = share of shots that read all zeros.",
]


def next_step():
    st.session_state.step = STEPS[(STEPS.index(st.session_state.get("step", STEPS[0])) + 1) % len(STEPS)]


st.subheader("Inside one kernel value, step by step")
Xtr0, ytr0 = r["Xtr"], r["ytr"]
pa_col, pb_col = st.columns(2)
ia = pa_col.slider("Point A (training point number)", 0, len(Xtr0) - 1, key="pa",
                   help="Pick any training point. Its 2 features become rotation angles.")
ib = pb_col.slider("Point B (training point number)", 0, len(Xtr0) - 1, key="pb",
                   help="Set B equal to A to see the circuit undo itself exactly.")
pa_col.caption(f"A = ({Xtr0[ia, 0]:.2f}, {Xtr0[ia, 1]:.2f}), class {ytr0[ia]}")
pb_col.caption(f"B = ({Xtr0[ib, 0]:.2f}, {Xtr0[ib, 1]:.2f}), class {ytr0[ib]}")

st.markdown(f"**The circuit behind K(A, B)** for {n_qubits} qubits, depth {depth}:")
st.image(circuit_png(n_qubits, depth, tuple(Xtr0[ia]), tuple(Xtr0[ib])), width="stretch")
st.caption("Read left to right; each line is one qubit. RY boxes rotate a qubit by A's numbers (in radians). "
           "A dot joined to ⊕ is a CNOT, which entangles neighbours. Boxes marked † are the same gates run "
           "backwards with B's numbers (X† is a backwards CNOT, which is a CNOT again). The meters measure.")

states = get_stages(dataset, noise, ia, ib, n_qubits, depth)
k_exact = float(np.abs(states[2][0]) ** 2)
sc1, sc2 = st.columns([4, 1])
step = sc1.radio("Step", STEPS, horizontal=True, key="step", label_visibility="collapsed")
sc2.button("Next step", on_click=next_step, width="stretch")
si = STEPS.index(step)
st.info(STEP_TEXT[si])

mkey = (dataset, noise, ia, ib, n_qubits, depth)
if st.session_state.get("mkey") != mkey:
    st.session_state.update(mkey=mkey, outcomes=[])
outcomes = st.session_state.outcomes
psi = states[min(si, 2)]
title = ["Start: all qubits |0⟩", "After encoding A", "After running B backwards", "Before measuring"][si]
if si == 3:
    b1, b2, b3 = st.columns(3)
    probs = np.abs(states[2]) ** 2
    rng = np.random.default_rng()
    if b1.button("Measure once", width="stretch"):
        outcomes.append(int(rng.choice(len(probs), p=probs / probs.sum())))
    if b2.button("Measure ×100", width="stretch"):
        outcomes.extend(rng.choice(len(probs), 100, p=probs / probs.sum()).tolist())
    if b3.button("Clear the counts", width="stretch"):
        outcomes.clear()
    if outcomes:
        psi = basis_state(outcomes[-1], n_qubits)
        title = f"Collapsed to {outcomes[-1]:0{n_qubits}b}"

bloch_view(bloch_vectors(psi, n_qubits), title)
v1, v2 = st.columns([3, 2])
with v1:
    fig = amp_fig(psi, n_qubits)
    st.pyplot(fig)
    plt.close(fig)
with v2:
    if si == 3:
        zeros = sum(o == 0 for o in outcomes)
        st.metric("Estimated K(A, B)", f"{zeros / len(outcomes):.2f}" if outcomes else "–",
                  f"exact {k_exact:.3f}", delta_color="off", delta_arrow="off")
        st.caption(f"{zeros} of {len(outcomes)} shots read all zeros.")
    else:
        st.metric("P(all zeros) right now", f"{np.abs(psi[0]) ** 2:.3f}",
                  "this is K(A, B)" if si == 2 else "not yet the kernel", delta_color="off", delta_arrow="off")
st.caption("Bar height = |amplitude|², the chance of reading that bitstring (qubit 0 is the leftmost bit). "
           "Bar colour = the phase of the amplitude. Ry and CNOT keep every amplitude a real number, so here the "
           "phase is only ever 0 or π. Phase does not change a single reading, but it decides which amplitudes "
           "cancel when B's gates run backwards.")

# Hilbert-space view
st.subheader("Inside the quantum feature space")
P = kernel_pca(r["Ktr"])
lift_view(r, P)
lin2 = SVC(kernel="linear").fit(r["Xtr"], r["ytr"]).score(r["Xtr"], r["ytr"])
m1, m2 = st.columns(2)
m1.metric("Straight line, 2 features", f"{lin2:.0%}", "train accuracy", delta_color="off")
# a QSVM is a flat cut in the full quantum feature space, so its train accuracy is that number
m2.metric("Flat cut, full quantum space", f"{r['acc_q'][1]:.0%}", "train accuracy", delta_color="off")
st.markdown("""
Press *Play the lift* to start. The two numbers above are the real test, both measured on the
training points. The first is the best straight cut on your 2 features. The second is a flat cut in
the *full* quantum feature space, which is exactly what the QSVM makes. If the second number is
higher, the lift made the data easier to separate. Try the *Circles* dataset to see a big jump.
""")
with st.expander("What the lift shows, and what it does not"):
    st.markdown("""
**At the start:** your data as it really is, flat on the page. The two classes are tangled, so no straight line splits them.

**After the lift:** the same training points move to where the quantum circuit puts them. The full space has
far too many directions to draw, so we show only the 3 directions that matter most (a method
called *kernel PCA*). That is a shadow of the real space, so the colours may overlap here even
when they separate in the full space. Drag the 3-D view to look from other angles, or press *Replay the lift* to run it again.
""")


# ---------- Panel 3: VQC training ----------
@st.cache_data
def load_plateau():
    return json.loads((Path(__file__).parent / "plateau.json").read_text())


st.header("2. Training a variational circuit (VQC): when learning works")
st.write("A VQC is a circuit whose rotation angles are knobs. We turn the knobs to lower a loss, "
         "just like training a small neural network.")
t1, t2 = st.columns(2)
v_layers = t1.slider("Ansatz layers (circuit depth)", 1, 3, 2,
                     help="Layers of trainable rotations + entangling gates in the VQC.")
v_lr = t2.slider("Learning rate", 0.01, 0.3, 0.1, 0.01,
                 help="Step size: how far each update moves the angles. Too big overshoots, too small crawls.")
pl = load_plateau()
if st.button("Train again from a new random start"):
    st.session_state.seed = st.session_state.get("seed", 0) + 1
seed = st.session_state.get("seed", 0)
vkey = (dataset, noise, v_layers, v_lr, seed)
Xtr_v, Xte_v, ytr_v, yte_v = load_data(dataset, noise)

a, b = st.columns(2)
with a:
    st.markdown(f"**VQC classifier: {V_QUBITS} qubits, {v_layers} layers.** Watch the loss fall:")
    slot = st.empty()
    if st.session_state.get("vkey") != vkey:  # new settings: train now, drawing every epoch

        def live(losses):
            if len(losses) % 2 == 0:
                fig = loss_fig(losses)
                slot.pyplot(fig)
                plt.close(fig)

        res = train_classifier(Xtr_v, ytr_v, Xte_v, yte_v, n_qubits=V_QUBITS, layers=v_layers,
                               lr=v_lr, seed=seed, epochs=EPOCHS, callback=live)
        knobs = top_knobs(res["weights"], Xtr_v, ytr_v, V_QUBITS, v_layers)
        surface = cost_surface(res["weights"], Xtr_v, ytr_v, V_QUBITS, v_layers, knobs)
        st.session_state.update(vkey=vkey, vres=res, vsurface=surface, vknobs=knobs)
    res = st.session_state.vres
    fig = loss_fig(res["losses"])
    slot.pyplot(fig)
    plt.close(fig)
    st.metric("Test accuracy", f"{res['test_acc']:.0%}", f"train {res['train_acc']:.0%}", delta_color="off")
with b:
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for n, col in zip(("2", "6", "10"), (PLUM, MAGENTA, ORCHID)):
        ax.plot(pl["training"][n], color=col, lw=2, label=f"{n} qubits")
    ax.set(xlabel="step", ylabel="cost (1 = stuck at the start)", ylim=(0, 1.05),
           title="Same training recipe, more qubits: it stalls")
    ax.legend()
    st.pyplot(fig)

st.markdown("Left: the loss falls as the circuit learns. Right: the same recipe stalls as qubits are added.")
with st.expander("Explain these two charts"):
    st.markdown("""
**Left:** a 4-qubit VQC classifier trained on the same data, drawn live while it trains. Change
the layers or learning rate (or press the button) and it trains again in front of you. Each epoch
the optimiser nudges every angle a little, and the loss drops: the circuit is learning. The gradients it follows are computed
exactly by the *parameter-shift rule*: run the circuit twice with one angle nudged forward and
backward, and the difference is the slope.

**Right:** a different task, chosen to expose a problem. We ask a circuit to push the chance of
reading "all zeros" to 100%, using plain gradient descent, and change only the number of qubits.
At 2 qubits the cost falls straight to zero. At 6 qubits it crawls for about 50 steps before it
finally drops. At 10 qubits the line is almost flat for the whole run. The circuit
is not broken: the slope itself is almost zero everywhere. That is a **barren plateau**, next.
""")

st.subheader("Turn two of the circuit's knobs yourself")
w_tr = res["weights"]
knobs = st.session_state.vknobs  # the two angles that change the loss the most
(l1, q1), (l2, q2) = knobs
a0, b0 = float(w_tr[l1, q1, 1] % (2 * np.pi)), float(w_tr[l2, q2, 1] % (2 * np.pi))
s1, s2 = st.columns(2)
ang1 = s1.slider(f"Angle 1 (qubit {q1}, layer {l1 + 1})", 0.0, 6.28, round(a0, 2), 0.05, key=f"a1{vkey}",
                   help="One trainable rotation angle, in radians. Starts at its trained value.")
ang2 = s2.slider(f"Angle 2 (qubit {q2}, layer {l2 + 1})", 0.0, 6.28, round(b0, 2), 0.05, key=f"a2{vkey}",
                   help="A second trainable angle. Both are the two that change the loss the most.")
loss_you = cost_at(w_tr, Xtr_v, ytr_v, V_QUBITS, v_layers, knobs, ang1, ang2)
k1, k2 = st.columns(2)
with k1:
    V = st.session_state.vsurface
    surface_view(V, float(V.min()), float(V.max()), "Loss as you turn the two knobs", "knobs",
                 star=[a0, b0], you=[ang1, ang2],
                 alt="3-D loss surface over the two angles, with the trained point and your angles marked")
with k2:
    st.metric("Loss at your angles", f"{loss_you:.2f}", f"trained: {res['losses'][-1]:.2f}", delta_color="off")
    st.markdown("""
Every point on this surface is one setting of the two knobs; its height and colour are the loss.
Low and dark means a low loss (good). The white ball is where training ended, so it sits in a dark
valley. Drag the surface to look around it. Slide the
two angles away from it and watch the loss climb. That valley is the **minimum** that training
looks for. We picked the two angles that change the loss the most; all the other circuit angles
are held at their trained values. Note the map repeats every 2 pi, because an angle that goes
all the way round is back where it started.
""")

# ---------- Panel 4: barren plateau ----------
st.header("3. Barren plateaus: when the slope vanishes")
p1, p2 = st.columns(2)
pl_layers = p1.select_slider("Layers in the sweep", pl["layers"], value=pl["layers"][-1],
                             help="Circuit depth used for the gradient-variance experiment.")
land_q = p2.slider("Qubits for the landscape view", 2, 10, key="land_q",
                   help="Watch the 3-D cost surface flatten as qubits are added.")
q = pl["qubits"]

a, b = st.columns(2)
with a:
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.semilogy(q, pl["variance"]["global"][str(pl_layers)], "o-", color=MAGENTA, lw=2.2, label="global cost (all qubits)")
    ax.semilogy(q, pl["variance"]["local"][str(pl_layers)], "s--", color=PLUM, lw=2.2, label="local cost (one qubit)")
    ax.set(xlabel="number of qubits", ylabel="variance of the gradient (log scale)",
           title="Gradient variance vs qubits (50 random starts each)", xticks=q)
    ax.legend()
    st.pyplot(fig)
with b:
    @st.cache_data(show_spinner="Scanning the cost landscape...")
    def get_landscape(n):
        return landscape(n)

    # fixed 0..1 height scale, so the flattening as qubits grow is visible
    surface_view(get_landscape(land_q), 0.0, 1.0, f"Cost landscape, {land_q} qubits (global cost)",
                 "landscape", ball=True,
                 alt=f"3-D cost landscape for {land_q} qubits with a ball rolling downhill")

st.markdown("Left: the slope shrinks as qubits grow. Right: the landscape itself goes flat. Press *Play* on it.")
with st.expander("Explain these two views"):
    st.markdown("""
**Left:** we start the circuit's angles at random 50 times, measure one slope each time, and plot
how much those slopes vary. The y-axis is logarithmic. The magenta line (global cost) drops by
orders of magnitude as qubits grow: with more qubits the slope is almost always about zero, so
the optimiser has nothing to follow. This is the quantum version of **vanishing gradients** in
deep networks. The dark plum line (cost on one qubit only) also falls, but far more slowly: about a
few hundred times from 2 to 10 qubits, against about a hundred thousand times for the magenta line.
Changing the layer count shifts the lines only a little in this range.

**Right:** the cost as two angles change, as a 3-D surface. With few qubits you see hills and
valleys, and a **global minimum** (dark) that an optimiser can find. Press *Play*: the pink ball is plain
gradient descent on this surface. It rolls downhill along the slope, and restarts from a random
spot every few seconds; *Pause* stops it. Drag the qubit slider up: the surface sinks to one flat sheet, the slope
readout drops towards zero, and the ball stops moving. There is nowhere to roll downhill, so
training stalls.
""")
st.markdown("""
**Takeaway:** more qubits and deeper circuits are not automatically better. Choosing a
local cost, shallow circuits, or a smart starting point keeps the landscape trainable.
""")

# ---------- Section 4: takeaways and quiz ----------
st.header("4. What to remember")
with st.container(border=True):
    st.markdown("""
**Key takeaways**

- A quantum kernel is a similarity score: encode A, run B's encoding backwards, and count how often
  the qubits come back to all zeros.
- The circuit works in a 2ⁿ-dimensional space, which can make tangled data separable, but bigger
  circuits are not automatically better.
- Real hardware only gives counts (shots) and adds gate noise. Together they blur the kernel.
- Trainable circuits can hit barren plateaus: the slope vanishes as qubits grow, so training stalls.
  Local costs and shallow circuits help.

**Where this is heading:** quantum kernels and variational circuits are being researched for tasks
such as classifying molecules, detecting fraud and sorting particle-physics events. Today's
devices are small and noisy, and no clear advantage over classical methods on real data has been
shown yet: the noise and plateau sections show two reasons why.
""")

st.subheader("Check yourself")
QUIZ = [
    ("What number does the quantum kernel K(A, B) report?",
     ["The distance between A and B on the page",
      "The chance of reading all zeros after encoding A and running B's encoding backwards",
      "The number of qubits that agree"], 1,
     "The circuit undoes itself when A = B, so the all-zeros chance measures how alike A and B are."),
    ("On a Bloch sphere, a qubit's arrow is shorter than 1. What does that mean?",
     ["The qubit has been measured", "The qubit is entangled with the other qubits",
      "The qubit is in state |0⟩"], 1,
     "An entangled qubit has no state of its own, so its own arrow shrinks (step 2 above)."),
    ("Why does a real device report a slightly different kernel value every time?",
     ["Each measurement collapses to one random bitstring, so the value is estimated from a finite number of shots",
      "The data changes between runs", "The SVM picks random weights"], 0,
     "Try *Measure ×100* in the step-through: the estimate wobbles around the exact value."),
    ("Gate noise pulls every kernel value towards which number?",
     ["0", "1", "1/2ⁿ, the all-zeros chance of a fully random state"], 2,
     "A fully scrambled state gives every bitstring the same chance, 1/2ⁿ."),
    ("You add qubits to a circuit trained with a global cost. What happens to the gradient?",
     ["It grows, so training is faster", "It stays the same",
      "It shrinks exponentially, so training stalls"], 2,
     "That is the barren plateau in section 3: the variance falls by orders of magnitude."),
]
score = 0
for i, (q, opts, ans, why) in enumerate(QUIZ):
    pick = st.radio(f"**{i + 1}.** {q}", opts, index=None, key=f"quiz{i}")
    if pick is not None:
        ok = opts.index(pick) == ans
        score += ok
        (st.success if ok else st.error)(("Right. " if ok else "Not quite. ") + why)
answered = sum(st.session_state.get(f"quiz{i}") is not None for i in range(len(QUIZ)))
if answered:
    st.metric("Your score", f"{score} / {len(QUIZ)}", f"{answered} answered", delta_color="off")
