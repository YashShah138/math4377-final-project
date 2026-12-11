"""Linearized symmetry breaking (report Section 3.3).

Each hidden unit i has its own parameter vector phi_i = (r_i1, r_i2, c_i, v_i):
its row of W1, its bias b1_i and its output weight w2_i. Its contribution to
the logit is psi(phi; x) = v * tanh(r . x + c).

Near a symmetric point (all phi_i equal to phi), write phi_i = phi + d_i with
sum_i d_i = 0. To first order in d the output does not change, and one
gradient descent step maps each deviation by

    d_i  <-  (I - lr * M) d_i,     M = (1/n) sum_j (p_j - y_j) Hess_phi psi(phi; x_j)

where p_j is the prediction of the symmetric network. A negative eigenvalue
of M makes the symmetric point unstable in that direction.
"""

import numpy as np
from src.model import forward

def unit_params(params):
    # (k, 4) array whose row i is phi_i = (W1[i, 0], W1[i, 1], b1[i], w2[i])
    return np.column_stack([params["W1"], params["b1"], params["w2"]])

def deviations(params):
    # phi_i minus the mean over units; the rows sum to zero
    phi = unit_params(params)
    return phi - phi.mean(axis=0)

def instability_matrix(params, X, y):
    # M for a symmetric network (uses hidden unit 0 as the shared phi)
    n = len(y)
    Xt = np.column_stack([X, np.ones(n)])          # rows (x1, x2, 1)
    r_c = np.r_[params["W1"][0], params["b1"][0]]  # (r1, r2, c)
    v = params["w2"][0]
    p, _ = forward(params, X)
    e = (p - y) / n                                # weights (p_j - y_j) / n
    g = np.tanh(Xt @ r_c)
    s = 1.0 - g**2
    M = np.zeros((4, 4))
    # d^2 psi / d(r,c)^2 = -2 v g (1 - g^2) x~ x~^T
    M[:3, :3] = (Xt * (e * v * (-2.0 * g * s))[:, None]).T @ Xt
    # d^2 psi / d(r,c) dv = (1 - g^2) x~,   d^2 psi / dv^2 = 0
    M[:3, 3] = M[3, :3] = (Xt * (e * s)[:, None]).sum(axis=0)
    return M
