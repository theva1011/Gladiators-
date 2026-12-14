"""Quantum kernel for QSVM, built with the overlap (compute-uncompute) method.

Idea: encode point A into qubits, then run the encoding of point B backwards.
If A and B are similar the qubits return to |00..0>, so
    kernel(A, B) = probability of reading all zeros.
"""
import numpy as np
import pennylane as qml

CHUNK = 20000  # pairs per batched call, keeps memory small at 6 qubits


def tile_features(X, n_qubits):
    """One feature per qubit. Our data has 2 features, so they repeat across qubits.

    shortcut: repeating features adds no new information, only more circuit
    structure; upgrade to real extra features only if the dataset has them.
    """
    X = np.atleast_2d(X)
    return X[:, np.arange(n_qubits) % X.shape[1]]


def feature_map(x, n_qubits, depth):
    """Angle encoding (Ry per qubit) + a ring of CNOTs, repeated `depth` times."""
    for _ in range(depth):
        qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
        for w in range(n_qubits):  # CNOT ring entangles neighbouring qubits
            qml.CNOT(wires=[w, (w + 1) % n_qubits])


def make_circuit(n_qubits, depth):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(a, b):
        feature_map(a, n_qubits, depth)  # forward with A's angles
        qml.adjoint(feature_map)(b, n_qubits, depth)  # backward with B's angles
        return qml.probs(wires=range(n_qubits))

    return circuit


def _overlaps(circuit, A, B):
    """Kernel value for each row pair (A[i], B[i]); PennyLane batches the rows."""
    out = [circuit(A[s:s + CHUNK], B[s:s + CHUNK])[:, 0] for s in range(0, len(A), CHUNK)]
    return np.concatenate(out)


def kernel_matrix(XA, XB=None, n_qubits=4, depth=2):
    """Gram matrix of quantum kernel values.

    XB=None -> square, symmetric matrix: diagonal is 1 (no circuit), only i<j computed.
    XB given -> rectangular matrix (e.g. test points x training points).
    """
    circuit = make_circuit(n_qubits, depth)
    A = tile_features(XA, n_qubits)
    if XB is None:
        n = len(A)
        i, j = np.triu_indices(n, k=1)
        K = np.eye(n)
        K[i, j] = K[j, i] = _overlaps(circuit, A[i], A[j])
        return K
    B = tile_features(XB, n_qubits)
    i, j = np.meshgrid(range(len(A)), range(len(B)), indexing="ij")
    return _overlaps(circuit, A[i.ravel()], B[j.ravel()]).reshape(len(A), len(B))


def gate_count(n_qubits, depth):
    """Gates in one kernel circuit: per layer one Ry and one CNOT per qubit, run forward and backward."""
    return 2 * depth * 2 * n_qubits


def measure_kernel(K, n_qubits, depth, p_noise=0.0, shots=None, seed=0, symmetric=False):
    """What a real device would report instead of the exact kernel.

    Noise: a simple *global depolarizing* model. Each gate works with probability (1 - p);
    otherwise the qubits are scrambled to the fully mixed state, where every bitstring has
    chance 1/2^n. After G gates: P(all zeros) = (1-p)^G * K + (1 - (1-p)^G) / 2^n.
    shortcut: real hardware noise is local and gate-specific; this global model keeps the
    main effect (kernel values shrink towards 1/2^n) and is the usual first approximation.

    Shots: the device runs the circuit `shots` times and counts all-zeros outcomes, so the
    estimate is Binomial(shots, P) / shots. shots=None means exact probabilities.
    """
    keep = (1 - p_noise) ** gate_count(n_qubits, depth)
    P = keep * np.asarray(K) + (1 - keep) / 2 ** n_qubits
    if not shots:
        return P
    rng = np.random.default_rng(seed)
    if not symmetric:
        return rng.binomial(shots, P) / shots
    i, j = np.triu_indices(len(P))  # sample each pair once, then mirror
    S = np.empty_like(P)
    S[i, j] = rng.binomial(shots, P[i, j]) / shots
    S[j, i] = S[i, j]
    return S
