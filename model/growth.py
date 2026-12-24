# Copyright (C) 2026 Fran Globlek
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Eq. 7 and mixed models for growth against dose. Sampling errors of measures on the same group are correlated."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

same = lambda codes: (codes[:, None] == codes[None, :]).astype(float)


def eq7(E, K):
    "a curve that levels off, in units of its fastest growth G. It gives half of G at K weekly sets"
    return E / (K + E)


def average_of_eq7(E, K1, K2):
    "mean of Eq. 7 over ln K spread evenly from ln K1 to ln K2 (Appendix F)"
    return np.log((1 + E / K1) / (1 + E / K2)) / np.log(K2 / K1)


def _setup(D, correlation):
    codes = [pd.factorize(D[c])[0] for c in ("group", "study", "measure")]
    v = D.variance.to_numpy(float)
    V0 = same(codes[0]) * correlation * np.outer(np.sqrt(v), np.sqrt(v))
    np.fill_diagonal(V0, v)
    return D.growth.to_numpy(float), codes, V0


def _gls(X, y, V):
    L = np.linalg.cholesky(V)
    Xi, yi = np.linalg.solve(L, X), np.linalg.solve(L, y)
    A = Xi.T @ Xi
    b = np.linalg.solve(A, Xi.T @ yi)
    e = yi - Xi @ b
    return .5 * (2 * np.log(np.diag(L)).sum() + e @ e), b, A


def _clustered(X, y, V, b, A, study):
    "standard errors clustered by study"
    Ai, Vi, res, n = np.linalg.inv(A), np.linalg.inv(V), y - X @ b, study.max() + 1
    M = sum(np.outer(g, g) for g in (X.T @ Vi[:, study == k] @ res[study == k] for k in range(n)))
    return np.sqrt(np.maximum(np.diag(Ai @ M @ Ai * n / (n - 1)), 0))


def absolute(D, x, correlation=.5, sizes=None):
    """growth = b x with random study, measure within study, group and row effects, by maximum likelihood."""
    D = D.reset_index(drop=True)
    y, (gi, si, pi), V0 = _setup(D, correlation)
    X, G, S, M = np.asarray(x, float).reshape(len(y), -1), same(gi), same(si), same(pi)
    cov = lambda t: V0 + np.exp(2 * t[0]) * G + np.exp(2 * t[1]) * np.eye(len(y)) + np.exp(2 * t[2]) * S + np.exp(2 * t[3]) * M
    if sizes is None:
        sizes = minimize(lambda t: _gls(X, y, cov(t))[0], (-1.8, -2., -1.1, -1.), method="Nelder-Mead",
                         options=dict(xatol=2e-3, fatol=1e-3, maxiter=3000)).x
    V = cov(sizes)
    f, b, A = _gls(X, y, V)
    return dict(b=float(b[0]), se=float(_clustered(X, y, V, b, A, si)[0]), loglik=float(-f), sizes=sizes, V=V, all=[float(q) for q in b])


def within(D, x=None, correlation=.5):
    """The same within studies: every measure of every study has its own intercept."""
    D = D.reset_index(drop=True)
    y, (gi, si, pi), V0 = _setup(D, correlation)
    own = np.eye(pi.max() + 1)[pi]
    X = own if x is None else np.c_[np.asarray(x, float), own]
    G = same(gi)
    cov = lambda t: V0 + np.exp(2 * t[0]) * G + np.exp(2 * t[1]) * np.eye(len(y))
    t = min((minimize(lambda t: _gls(X, y, cov(t))[0], s, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-4, maxiter=4000))
             for s in ((-1.5, -2.), (-3., -1.))), key=lambda o: o.fun).x
    V = cov(np.maximum(t, -6))
    f, b, A = _gls(X, y, V)
    return dict(loglik=float(-f), b=float(b[0]), se=float(_clustered(X, y, V, b, A, si)[0]), se_model=float(np.sqrt(np.linalg.inv(A)[0, 0])))


def leave_one_study_out(D, x):
    """Every study predicted with the constant of the others (sizes of the random effects from all studies)."""
    y, si, x = D.growth.to_numpy(float), pd.factorize(D.study)[0], np.asarray(x, float)
    V, p, constants = absolute(D, x)["V"], np.zeros(len(y)), []
    for s in range(si.max() + 1):
        i, a = si == s, si != s
        k = np.linalg.solve(V[np.ix_(a, a)], x[a])
        constants.append(float(k @ y[a] / (k @ x[a])))
        p[i] = constants[-1] * x[i]
    return p, constants


def center(D, z, weights):
    """Differences from the weighted mean of the same measure in the same study."""
    z, pi = np.array(z, float), pd.factorize(D.measure)[0]
    for k in range(pi.max() + 1):
        i = pi == k
        z[i] -= np.average(z[i], weights=weights[i])
    return z
