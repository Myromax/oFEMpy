"""LOBPCG with gradient projection for Maxwell eigenproblems, port of solvers/lobpcgModProj.m."""

from __future__ import annotations

import warnings

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from ..linalg import ilu_factor, krylov_threads, spd_factor, symmetrize

__all__ = ["lobpcg_mod_proj"]

_EPS = np.finfo(float).eps


def lobpcg_mod_proj(X, S, M, n, maxit, tol, Y, dofs, YMY=None, preconditioner="chol", drop_tol=1e-3,
                    verbose=True):
    """LOBPCG for ``S x = lambda M x`` with the gradient space projected out.

    ``X``: initial block (all DOFs or only the free DOFs), m columns;
    ``S``, ``M``: stiffness and mass matrix (all DOFs); ``n``: wanted
    eigenpairs (n <= m); ``tol``: tolerance of the relative backward error
    ``||S x - lambda M x|| / ((||S|| + |lambda| ||M||) ||x||)``;
    ``Y``: discrete gradients (columns vanish on the non-free DOFs, zero
    columns are removed); ``dofs``: free DOFs; ``YMY = Y^T M Y`` (computed
    if None).  ``preconditioner``: ``'chol'`` (exact solve with S + M) or
    ``'ict'`` (one application of an incomplete factorisation of S + M,
    ILU here as SciPy has no incomplete Cholesky), or a callable applying an
    approximation of (S + M)^-1 on the free DOFs to a block of vectors, e.g.
    ``HiptmairXu.from_problem(phys, S + M).apply`` for large problems.

    Returns ``X`` (M-orthonormal Ritz vectors on the free DOFs), the Ritz
    values ``l`` (m,), the backward errors ``Wn`` (maxit, m) and the Ritz
    values per iteration ``lh`` (maxit, m).

    The MATLAB argument order ``(X, S, M, C, n, maxit, tol, Y, YMY, dofs)``
    becomes ``(X, S, M, n, maxit, tol, Y, dofs, YMY)``.

    The BLAS threads are limited to ``linalg.KRYLOV_BLAS_THREADS`` during
    the iteration (cavity example: 20-40 % less time than with one thread
    per core).
    """
    with krylov_threads():
        return _lobpcg_mod_proj(X, S, M, n, maxit, tol, Y, dofs, YMY, preconditioner, drop_tol, verbose)


def _lobpcg_mod_proj(X, S, M, n, maxit, tol, Y, dofs, YMY, preconditioner, drop_tol, verbose):
    dofs = np.asarray(dofs)
    X = np.asarray(X)
    if X.shape[0] != dofs.size:
        X = X[dofs]
    m = X.shape[1]
    if n > m:
        raise ValueError(f"number of wanted eigenpairs ({n}) exceeds the block size ({m})")
    S = sps.csr_array(S)
    M = sps.csr_array(M)
    Y = sps.csc_array(Y)
    if YMY is None:
        YMY = Y.T @ M @ Y
    MY = sps.csr_array(Y.T @ M[:, dofs])
    M = sps.csr_array(M[dofs][:, dofs])
    S = sps.csr_array(S[dofs][:, dofs])
    Y = sps.csc_array(Y[dofs])

    # remove zero gradient columns, they make Y^T M Y singular
    keep = np.flatnonzero(np.diff(Y.indptr) > 0)
    Y = Y[:, keep]
    MY = MY[keep]
    YMY = sps.csr_array(YMY)[keep][:, keep]

    tau = 1e-14
    refresh = 10
    Wn = np.zeros((maxit, m))
    lh = np.zeros((maxit, m))

    dYMY = spd_factor(symmetrize(YMY))
    project = lambda U: U - Y @ dYMY.solve(MY @ U)
    if callable(preconditioner):
        precond = preconditioner
    elif preconditioner.lower() == "chol":
        dSM = spd_factor(symmetrize(S + M))
        precond = dSM.solve
    elif preconditioner.lower() in ("ict", "ilu"):
        precond = ilu_factor(symmetrize(S + M), drop_tol).solve
    else:
        raise ValueError("preconditioner must be 'chol', 'ict' or a callable")

    # norm estimates for the backward error (only scale the tolerance)
    NS = abs(spla.eigsh(S, k=1, which="LM", tol=1e-4, return_eigenvectors=False)[0])
    NM = abs(spla.eigsh(M, k=1, which="LM", tol=1e-4, return_eigenvectors=False)[0])

    # initial block: project out gradients, M-orthonormalise, Rayleigh-Ritz
    X = _orthonormalize(M, X, 10 * _EPS, tau)
    X = project(X)
    X = _orthonormalize(M, X, 10 * _EPS, tau)
    SX, MX = S @ X, M @ X
    Z, l = _ritz(X.T @ SX)
    X, SX, MX = X @ Z, SX @ Z, MX @ Z

    P = SP = MP = None
    q = 0  # first not yet converged eigenpair
    active = np.ones(m, dtype=bool)
    converged = False
    last_refresh = -1

    def backward_error(W, l, X):
        return np.linalg.norm(W, axis=0) / ((NS + np.abs(l) * NM) * np.linalg.norm(X, axis=0))

    for it in range(maxit):
        W = SX - MX * l
        Wn[it] = backward_error(W, l, X)
        # accept convergence only with freshly computed products
        if q < n and Wn[it, q] < tol and last_refresh < it:
            SX, MX = S @ X, M @ X
            last_refresh = it
            W = SX - MX * l
            Wn[it] = backward_error(W, l, X)
        lh[it] = l

        # soft locking in order
        while q < n and Wn[it, q] < tol:
            active[q] = False
            if verbose:
                print(f"Eig {q + 1} converged at iteration {it + 1}")
            q += 1
        if q >= n:
            converged = True
            if verbose:
                print(f"All {n} eigenpairs converged after {it + 1} iterations.")
            Wn, lh = Wn[: it + 1], lh[: it + 1]
            break

        W = W[:, active]
        if P is not None:
            P, SP, MP = P[:, active], SP[:, active], MP[:, active]

        # refresh the carried products
        if it - last_refresh >= refresh:
            SX, MX = S @ X, M @ X
            if P is not None:
                SP, MP = S @ P, M @ P
            last_refresh = it

        # X stays M-orthonormal; reorthonormalise only if it drifted
        X, MX, SX = _svqb_loop(X, MX, SX, tau, tau, False)
        if P is not None:
            P, SP, MP = _ortho_drop_carried(P, SP, MP, X, SX, MX, tau)

        # precondition, project out gradients, orthogonalise against [X, P]
        W = project(precond(W))
        V = X if P is None else np.hstack([X, P])
        MV = MX if P is None else np.hstack([MX, MP])
        W, MW = _ortho_drop(M, W, V, MV, tau)
        SW = S @ W

        # Rayleigh-Ritz on the M-orthonormal basis [X, W, P]
        blocks = [(X, SX, MX), (W, SW, MW)] + ([] if P is None else [(P, SP, MP)])
        B = np.hstack([b[0] for b in blocks])
        SB = np.hstack([b[1] for b in blocks])
        MB = np.hstack([b[2] for b in blocks])
        Z, theta = _ritz(B.T @ SB)
        Cx = Z[:, :m]
        l = theta[:m]
        X, SX, MX = B @ Cx, SB @ Cx, MB @ Cx
        Cp = Cx[m:]
        P, SP, MP = B[:, m:] @ Cp, SB[:, m:] @ Cp, MB[:, m:] @ Cp

    if not converged:
        warnings.warn(f"Maximum iterations reached, {n - q} of {n} eigenpairs did not converge.", stacklevel=3)
    return X, l, Wn, lh


def _ritz(G):
    """Eigenpairs of the symmetric projected matrix, ascending."""
    T, Z = sla.eigh((G + G.T) / 2)
    i = np.argsort(T)
    return Z[:, i], T[i]


# 2-norms of tall matrices are computed from their small Gram matrices
def _norm2(A):
    return np.sqrt(np.linalg.norm(A.T @ A, 2))


def _ortho_error(U, MU):
    return np.linalg.norm(U.T @ MU - np.eye(U.shape[1]), 2) / (_norm2(MU) * _norm2(U))


def _orthonormalize(M, U, tau_r, tau):
    return _svqb_loop(U, M @ U, None, tau_r, tau, False)[0]


def _ortho_drop(M, U, V, MV, tau):
    """M-orthogonalise U against V and M-orthonormalise it, dropping dependent columns."""
    tau_drop = 10 * _EPS
    nMV = _norm2(MV)
    MU = None
    for _ in range(3):
        U = U - V @ (MV.T @ U)
        MU = M @ U
        U, MU, _ = _svqb_loop(U, MU, None, tau_drop, tau, True)
        if U.shape[1] == 0 or np.linalg.norm(MV.T @ U, 2) / (nMV * _norm2(U)) <= tau:
            break
    return U, MU


def _ortho_drop_carried(U, SU, MU, V, SV, MV, tau):
    tau_drop = 10 * _EPS
    nMV = _norm2(MV)
    for _ in range(3):
        C = MV.T @ U
        U, SU, MU = U - V @ C, SU - SV @ C, MU - MV @ C
        U, MU, SU = _svqb_loop(U, MU, SU, tau_drop, tau, True)
        if U.shape[1] == 0 or np.linalg.norm(MV.T @ U, 2) / (nMV * _norm2(U)) <= tau:
            break
    return U, SU, MU


def _svqb_loop(U, MU, SU, tau_r, tau, allow_drop):
    """Repeated SVQB until U^T M U = I up to tau or the error stops halving."""
    if U.shape[1] == 0:
        return U, MU, SU
    e = _ortho_error(U, MU)
    for j in range(10):
        if U.shape[1] == 0 or e <= tau:
            return U, MU, SU
        T = _svqb(U, MU, tau_r, allow_drop and j > 0)
        U, MU = U @ T, MU @ T
        if SU is not None:
            SU = SU @ T
        e_old = e
        e = _ortho_error(U, MU) if U.shape[1] else 0.0
        if e > e_old / 2:
            break
    if e > 1e-10:
        warnings.warn(f"M-orthonormalisation only reached {e:.1e}.", stacklevel=3)
    return U, MU, SU


def _svqb(U, MU, tau, drop):
    """SVQB transformation U -> U T; small Gram eigenvalues are clamped or dropped."""
    G = U.T @ MU
    D = np.diag(np.diag(G) ** -0.5)
    G = D @ G @ D
    theta, Z = sla.eigh((G + G.T) / 2)
    if drop:
        J = theta >= tau * np.abs(theta).max()
        Z, theta = Z[:, J], theta[J]
    else:
        theta = np.maximum(theta, tau * np.abs(theta).max())
    return D @ Z @ np.diag(theta ** -0.5)
