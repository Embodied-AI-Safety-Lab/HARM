"""Keep the Linux reference path and avoid NumPy 2.2.6 Accelerate matmul warnings on macOS."""
import sys
import numpy as np

def product(a,b):
    if sys.platform != 'darwin':
        return a @ b
    left = '...ij' if a.ndim > 1 else 'j'
    right = '...jk' if b.ndim > 1 else 'j'
    out = '...' + ('i' if a.ndim > 1 else '') + ('k' if b.ndim > 1 else '')
    value = np.einsum(left + ',' + right + '->' + out, a, b, optimize=False)
    if not np.isfinite(value).all():
        raise FloatingPointError("Nonfinite matrix product")
    return value

def symmetric_pinv(matrix):
    if sys.platform != 'darwin':
        return np.linalg.pinv(matrix, rcond=1e-9, hermitian=True)
    # Apply the same relative eigenvalue cutoff to a symmetric inertia matrix.
    eigenvalues, vectors = np.linalg.eigh(matrix)
    limit = 1e-9 * abs(eigenvalues).max(axis=-1,keepdims=True)
    reciprocal = np.divide(1., eigenvalues, where=abs(eigenvalues)>limit,
                           out=np.zeros_like(eigenvalues))
    return product(vectors*reciprocal[...,None,:], vectors.swapaxes(-1,-2))
