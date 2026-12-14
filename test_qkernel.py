"""Self-check: run `python test_qkernel.py`."""
import numpy as np

from qkernel import kernel_matrix, make_circuit, measure_kernel, tile_features

rng = np.random.default_rng(0)
X = rng.uniform(0, np.pi, size=(8, 2))

# 1. A point against itself must give exactly 1.0 (run through the real circuit).
for n_qubits in (2, 4):
    c = make_circuit(n_qubits, 2)
    a = tile_features(X[:1], n_qubits)
    assert np.isclose(c(a, a)[0, 0], 1.0), "K(x,x) != 1"

# 2. Gram matrix: symmetric, ones on the diagonal, values are probabilities.
K = kernel_matrix(X, n_qubits=4, depth=2)
assert np.allclose(K, K.T) and np.allclose(np.diag(K), 1)
assert K.min() >= -1e-9 and K.max() <= 1 + 1e-9

# 3. Rectangular path agrees with the symmetric path.
assert np.allclose(kernel_matrix(X, X, n_qubits=4, depth=2), K)
# 4. Measurement model: exact and noiseless returns K; noise pulls values towards 1/2^n;
#    shots give multiples of 1/shots and keep the matrix symmetric.
assert np.allclose(measure_kernel(K, 4, 2), K)
Kn = measure_kernel(K, 4, 2, p_noise=0.5)
assert np.allclose(Kn, 1 / 16, atol=1e-3)
Ks = measure_kernel(K, 4, 2, shots=100, seed=1, symmetric=True)
assert np.allclose(Ks, Ks.T) and np.allclose(Ks * 100, np.round(Ks * 100))
print("all kernel checks passed")
