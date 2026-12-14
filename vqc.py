"""Variational quantum circuit (VQC): classifier training and barren-plateau tools.

A VQC is a circuit with adjustable angles (the "weights"). A classical optimiser
tweaks the weights to lower a cost, like training a tiny neural network.
Gradients come from the parameter-shift rule, which PennyLane applies automatically.
"""
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp


# ---------- VQC classifier (panel 3) ----------
def _classifier(n_qubits, layers):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, diff_method="parameter-shift")
    def circuit(weights, x):
        qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")  # data -> angles
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))  # trainable part
        return qml.expval(qml.PauliZ(0))  # a number in [-1, 1]: the prediction

    return circuit


def train_classifier(Xtr, ytr, Xte, yte, n_qubits=4, layers=2, epochs=40, lr=0.1, seed=0, callback=None):
    """Train on +1/-1 labels with squared error. Returns loss per epoch and accuracies.

    callback(losses_so_far) is called after every epoch, so the page can draw the loss live.
    """
    circuit = _classifier(n_qubits, layers)
    tile = lambda X: X[:, np.arange(n_qubits) % X.shape[1]]
    A, B = tile(Xtr), tile(Xte)
    ysign = 2 * ytr - 1
    rng = np.random.default_rng(seed)
    w = pnp.array(rng.uniform(0, 2 * np.pi, (layers, n_qubits, 3)), requires_grad=True)
    cost = lambda w: pnp.mean((circuit(w, A) - ysign) ** 2)
    opt = qml.AdamOptimizer(lr)
    losses = []
    for _ in range(epochs):
        w, c = opt.step_and_cost(cost, w)
        losses.append(float(c))
        if callback:
            callback(losses)
    acc = lambda X, y: float(np.mean((np.asarray(circuit(w, X)) > 0).astype(int) == y))
    return dict(losses=losses, train_acc=acc(A, ytr), test_acc=acc(B, yte), weights=np.array(w))


def _loss(circuit, w, A, y):
    return float(np.mean((np.asarray(circuit(pnp.array(w, requires_grad=False), A)) - y) ** 2))


def _setup(Xtr, ytr, n_qubits, layers):
    return _classifier(n_qubits, layers), Xtr[:, np.arange(n_qubits) % Xtr.shape[1]], 2 * ytr - 1


def top_knobs(weights, Xtr, ytr, n_qubits, layers):
    """The two Ry angles, as (layer, qubit), whose sweep changes the training loss the most.

    Some angles barely matter (e.g. ones the measured qubit cannot feel), so a slider on them
    would show a flat map. We pick the two that matter.
    """
    circuit, A, y = _setup(Xtr, ytr, n_qubits, layers)
    spread = []
    for l in range(layers):
        for q in range(n_qubits):
            vals = []
            for t in np.linspace(0, 2 * np.pi, 7):
                w = np.array(weights)
                w[l, q, 1] = t
                vals.append(_loss(circuit, w, A, y))
            spread.append((max(vals) - min(vals), l, q))
    spread.sort(reverse=True)
    return [(l, q) for _, l, q in spread[:2]]


def cost_surface(weights, Xtr, ytr, n_qubits, layers, knobs, grid=12):
    """Training loss as the two chosen Ry angles sweep 0..2pi; all other angles stay trained.

    Returns Z[b, a]: rows = angle 2, columns = angle 1.
    """
    circuit, A, y = _setup(Xtr, ytr, n_qubits, layers)
    ts = np.linspace(0, 2 * np.pi, grid)
    (l1, q1), (l2, q2) = knobs
    w = np.array(weights)
    Z = np.zeros((grid, grid))
    for i, a in enumerate(ts):
        for j, b in enumerate(ts):
            w[l1, q1, 1], w[l2, q2, 1] = a, b
            Z[j, i] = _loss(circuit, w, A, y)
    return Z


def cost_at(weights, Xtr, ytr, n_qubits, layers, knobs, a, b):
    """Training loss with the two chosen Ry angles set to (a, b)."""
    circuit, A, y = _setup(Xtr, ytr, n_qubits, layers)
    (l1, q1), (l2, q2) = knobs
    w = np.array(weights)
    w[l1, q1, 1], w[l2, q2, 1] = a, b
    return _loss(circuit, w, A, y)


# ---------- barren plateau (panel 4) ----------
def _cost_circuit(n_qubits, layers, kind):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, diff_method="parameter-shift")
    def circuit(weights):
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        if kind == "local":  # look at one qubit only
            return qml.expval(qml.PauliZ(0))
        # global: chance that ALL qubits read 0
        return qml.expval(qml.Projector(np.zeros(n_qubits, dtype=int), wires=range(n_qubits)))

    return circuit


def random_weights(n_qubits, layers, rng):
    return pnp.array(rng.uniform(0, 2 * np.pi, (layers, n_qubits, 3)), requires_grad=True)


def gradient_variance(n_qubits, layers, kind, samples=50, seed=0):
    """Variance, over random starting weights, of the gradient w.r.t. one weight."""
    circuit = _cost_circuit(n_qubits, layers, kind)
    rng = np.random.default_rng(seed)
    # weight [0,0,1] is an Ry; weight [0,0,0] is an Rz on |0>, which does nothing (gradient 0)
    grads = [qml.grad(circuit)(random_weights(n_qubits, layers, rng))[0, 0, 1] for _ in range(samples)]
    return float(np.var(grads))


def train_global_cost(n_qubits, layers=4, steps=60, lr=1.0, seed=0):
    """Plain gradient descent on cost = 1 - P(all zeros). Returns the cost per step.

    Plain descent (not Adam) on purpose: Adam rescales tiny gradients, which would hide the plateau.
    """
    circuit = _cost_circuit(n_qubits, layers, "global")
    w = random_weights(n_qubits, layers, np.random.default_rng(seed))
    opt = qml.GradientDescentOptimizer(lr)
    cost = lambda w: 1 - circuit(w)
    out = []
    for _ in range(steps):
        w, c = opt.step_and_cost(cost, w)
        out.append(float(c))
    return out


def landscape(n_qubits, layers=4, kind="global", grid=21, seed=0):
    """Cost over a 2-D slice (two Ry angles vary, the rest stay fixed). Z[b, a]: rows angle 2, columns angle 1."""
    circuit = _cost_circuit(n_qubits, layers, kind)
    rng = np.random.default_rng(seed)
    w = np.array(random_weights(n_qubits, layers, rng))
    ts = np.linspace(0, 2 * np.pi, grid)
    Z = np.zeros((grid, grid))
    for i, a in enumerate(ts):
        for j, b in enumerate(ts):
            w[0, 0, 1], w[0, 1, 1] = a, b  # two Ry angles (an Rz on |0> would change nothing)
            Z[j, i] = 1 - float(circuit(pnp.array(w))) if kind == "global" else float(circuit(pnp.array(w)))
    return Z
