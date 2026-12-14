import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import streamlit as st
from sklearn.datasets import make_circles, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from qkernel import kernel_matrix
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
def fit_all(dataset, noise, n_qubits, depth):
    Xtr, Xte, ytr, yte = load_data(dataset, noise)
    xx, yy = np.meshgrid(np.linspace(*LIM, GRID), np.linspace(*LIM, GRID))
    grid = np.c_[xx.ravel(), yy.ravel()]

    rbf = SVC(kernel="rbf").fit(Xtr, ytr)
    Ktr = kernel_matrix(Xtr, n_qubits=n_qubits, depth=depth)
    qsvm = SVC(kernel="precomputed").fit(Ktr, ytr)
    Kte = kernel_matrix(Xte, Xtr, n_qubits=n_qubits, depth=depth)
    Kgrid = kernel_matrix(grid, Xtr, n_qubits=n_qubits, depth=depth)
    return dict(
        Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, xx=xx, yy=yy, Ktr=Ktr,
        Z_rbf=rbf.decision_function(grid).reshape(xx.shape),
        Z_q=qsvm.decision_function(Kgrid).reshape(xx.shape),
        acc_rbf=(rbf.score(Xte, yte), rbf.score(Xtr, ytr)),
        acc_q=(qsvm.score(Kte, yte), qsvm.score(Ktr, ytr)),
    )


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


def loss_fig(losses, epochs=EPOCHS):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(range(1, len(losses) + 1), losses, color=COLORS[1], lw=2)
    ax.set(xlabel="epoch", ylabel="loss (squared error)", xlim=(1, epochs), ylim=(0, max(1.2, losses[0] * 1.05)))
    return fig


# ---------- page ----------
with st.sidebar:
    dataset = st.radio("Dataset", ["Moons", "Circles"])
    noise = st.slider("Noise", 0.05, 0.4, 0.15, 0.05)

st.title("Seeing quantum kernels: classical vs quantum boundaries")
st.write("A beginner's tour of the Quantum Support Vector Machine (QSVM). "
         "Everything runs on a quantum simulator, no real quantum hardware.")

# Panel 1 + 2
st.header("1. Same data, two ways to separate it")
c1, c2 = st.columns(2)
n_qubits = c1.slider("Number of qubits", 2, 6, 4)
depth = c2.slider("Circuit depth (feature-map layers)", 1, 3, 2)
r = fit_all(dataset, noise, n_qubits, depth)

left, mid, right = st.columns(3)
with left:
    st.pyplot(boundary_plot(r, r["Z_rbf"], "Classical SVM (RBF kernel)"))
    st.metric("Test accuracy", f"{r['acc_rbf'][0]:.0%}", f"train {r['acc_rbf'][1]:.0%}", delta_color="off")
with mid:
    st.pyplot(boundary_plot(r, r["Z_q"], f"QSVM ({n_qubits} qubits, depth {depth})"))
    st.metric("Test accuracy", f"{r['acc_q'][0]:.0%}", f"train {r['acc_q'][1]:.0%}", delta_color="off")
with right:
    st.pyplot(kernel_heatmap(r))

st.markdown(f"""
**What you are looking at**

- **Left:** a normal SVM. It draws the boundary using the *RBF kernel*, a standard formula
  for "how similar are two points".
- **Middle:** the same SVM, but the similarity numbers come from a **quantum circuit**.
  Triangles are test points the model never saw; accuracy is measured on them.
- **Right:** the table of every pair's similarity. Bright means "very similar". If the data is
  well separated you see bright blocks along the diagonal: points of the same class look alike
  to the quantum circuit.

**How a quantum kernel works, in four steps**

1. Each data value becomes a rotation angle on a qubit. This is called a *feature map*.
2. Run the circuit forward for point A, then backward for point B.
3. If A and B are similar, the qubits return to the all-zeros state. The chance of reading
   all zeros is the kernel value (1.0 means identical, near 0 means very different).
4. Hand that table of numbers to an ordinary SVM. That is the whole QSVM.

**Why "higher-dimensional space"?** {n_qubits} qubits live in a space with 2^{n_qubits} =
**{2 ** n_qubits} dimensions** (the *Hilbert space*), while your data has only 2 features. The
feature map lifts each point into that big space, where a straight cut can separate
shapes that no straight line separates on the flat page.

**Try this:** drag *depth* and *qubits*. More layers and qubits make the circuit more
expressive, so the boundary bends more. Notice that bigger is not always better.
Also switch to *Circles* in the sidebar and raise the noise.
""")
st.caption("Note: your 2 data features are repeated across qubits when you use more than 2 qubits.")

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
Press *Play the lift* to start.

**At the start:** your data as it really is, flat on the page. The two classes are tangled, so no straight line splits them.

**After the lift:** the same training points move to where the quantum circuit puts them. The full space has
far too many directions to draw, so we show only the 3 directions that matter most (a method
called *kernel PCA*). That is a shadow of the real space, so the colours may overlap here even
when they separate in the full space. Drag the 3-D view to look from other angles, or press *Replay the lift* to run it again.

The two numbers above are the real test, both measured on the training points. The first is the
best straight cut on your 2 features. The second is a flat cut in the *full* quantum feature
space, which is exactly what the QSVM makes. If the second number is higher, the lift made the
data easier to separate. Try the *Circles* dataset to see a big jump.
""")


# ---------- Panel 3: VQC training ----------
@st.cache_data
def load_plateau():
    return json.loads((Path(__file__).parent / "plateau.json").read_text())


st.header("2. Training a variational circuit (VQC): when learning works")
st.write("A VQC is a circuit whose rotation angles are knobs. We turn the knobs to lower a loss, "
         "just like training a small neural network.")
t1, t2 = st.columns(2)
v_layers = t1.slider("Ansatz layers (circuit depth)", 1, 3, 2)
v_lr = t2.slider("Learning rate", 0.01, 0.3, 0.1, 0.01)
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
ang1 = s1.slider(f"Angle 1 (qubit {q1}, layer {l1 + 1})", 0.0, 6.28, round(a0, 2), 0.05, key=f"a1{vkey}")
ang2 = s2.slider(f"Angle 2 (qubit {q2}, layer {l2 + 1})", 0.0, 6.28, round(b0, 2), 0.05, key=f"a2{vkey}")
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
pl_layers = p1.select_slider("Layers in the sweep", pl["layers"], value=pl["layers"][-1])
land_q = p2.slider("Qubits for the landscape view", 2, 10, 2)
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

**Takeaway:** more qubits and deeper circuits are not automatically better. Choosing a
local cost, shallow circuits, or a smart starting point keeps the landscape trainable.
""")
