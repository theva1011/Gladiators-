"""Statevectors for the step-through: the state after each stage of one kernel circuit.

Stages: 0 start |00..0>, 1 after encoding A, 2 after un-encoding B (then we measure).
"""
import numpy as np
import pennylane as qml

from qkernel import feature_map, tile_features


def stage_states(xa, xb, n_qubits, depth):
    """Return [psi_start, psi_after_A, psi_after_A_then_B_backwards], each of length 2^n."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def after_a(a):
        feature_map(a, n_qubits, depth)
        return qml.state()

    @qml.qnode(dev)
    def after_b(a, b):
        feature_map(a, n_qubits, depth)
        qml.adjoint(feature_map)(b, n_qubits, depth)
        return qml.state()

    a, b = tile_features(xa, n_qubits)[0], tile_features(xb, n_qubits)[0]
    start = np.zeros(2 ** n_qubits, dtype=complex)
    start[0] = 1
    return [start, np.asarray(after_a(a)), np.asarray(after_b(a, b))]


def bloch_vectors(psi, n_qubits):
    """Bloch vector (x, y, z) of each qubit, from its reduced density matrix.

    Length 1: the qubit has a pure state of its own. Shorter: it is entangled with the others.
    Wire 0 is the leftmost bit of the bitstring (PennyLane's ordering).
    """
    t = np.asarray(psi).reshape([2] * n_qubits)
    out = []
    for q in range(n_qubits):
        m = np.moveaxis(t, q, 0).reshape(2, -1)
        rho = m @ m.conj().T  # trace out every other qubit
        out.append([2 * rho[0, 1].real, -2 * rho[0, 1].imag, (rho[0, 0] - rho[1, 1]).real])
    return np.array(out)


def basis_state(index, n_qubits):
    psi = np.zeros(2 ** n_qubits, dtype=complex)
    psi[index] = 1
    return psi


if __name__ == "__main__":  # self-check
    for n in (2, 4):
        x = np.array([[0.7, 2.1]])
        s0, s1, s2 = stage_states(x, x, n, 2)
        assert np.allclose(np.abs(s2[0]) ** 2, 1), "A then A backwards must return to all zeros"
        assert np.allclose(np.linalg.norm(s1), 1)
        assert np.allclose(bloch_vectors(s0, n), [[0, 0, 1]] * n)
        r = np.linalg.norm(bloch_vectors(s1, n), axis=1)
        assert np.all(r <= 1 + 1e-9)
    # one qubit, Ry(pi/2): arrow along +x
    assert np.allclose(bloch_vectors(np.array([1, 1]) / np.sqrt(2), 1), [[1, 0, 0]])
    print("state checks passed")
