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
