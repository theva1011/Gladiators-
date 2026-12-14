from datetime import datetime, timedelta, timezone

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from sklearn.datasets import make_circles, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from qkernel import kernel_matrix

IST = timezone(timedelta(hours=5, minutes=30))
BUILD_START = datetime(2026, 12, 14, 8, 0, tzinfo=IST)
BUILD_END = datetime(2026, 12, 14, 12, 0, tzinfo=IST)  # our own 4-hour coding target
GRID = 30
LIM = (-0.3, np.pi + 0.3)
COLORS = ["#d95f02", "#1b9e77"]

st.set_page_config(page_title="Quantum kernels, visually", layout="wide")


# ---------- build-time countdown (sidebar, ticks every second) ----------
@st.fragment(run_every=1)
def countdown():
    now = datetime.now(IST)
    left = BUILD_END - now
    if left.total_seconds() <= 0:
        st.metric("Coding time left", "00:00:00")
        st.caption("Build window over.")
        return
    h, rem = divmod(int(left.total_seconds()), 3600)
    st.metric("Coding time left", f"{h:02d}:{rem // 60:02d}:{rem % 60:02d}")
    total = (BUILD_END - BUILD_START).total_seconds()
    st.progress(min(max(1 - left.total_seconds() / total, 0.0), 1.0))
    st.caption("Build target 08:00 to 12:00 IST. Submission closes 16:00.")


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
    ax.contourf(r["xx"], r["yy"], Z, levels=[-1e9, 0, 1e9], colors=COLORS, alpha=0.18)
    ax.contour(r["xx"], r["yy"], Z, levels=[0], colors="k", linewidths=1.5)
    for c in (0, 1):
        ax.scatter(*r["Xtr"][r["ytr"] == c].T, c=COLORS[c], s=28, label=f"class {c} (train)")
        ax.scatter(*r["Xte"][r["yte"] == c].T, c=COLORS[c], s=44, marker="^", edgecolors="k",
                   label=f"class {c} (test)")
    ax.set(title=title, xlim=LIM, ylim=LIM, xticks=[], yticks=[])
    ax.legend(fontsize=6, loc="lower right")
    return fig


def kernel_heatmap(r):
    order = np.argsort(r["ytr"])
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    im = ax.imshow(r["Ktr"][np.ix_(order, order)], cmap="viridis", vmin=0, vmax=1)
    ax.set(title="Quantum kernel matrix (points sorted by class)", xticks=[], yticks=[])
    fig.colorbar(im, ax=ax, fraction=0.046, label="similarity (0 to 1)")
    return fig


# ---------- page ----------
with st.sidebar:
    countdown()
    st.divider()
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
