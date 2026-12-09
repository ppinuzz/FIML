"""Adapter between the existing field inversion and the generic BO-IPOPT."""

import jax
import jax.numpy as jnp
# use float64, rather than float32
jax.config.update('jax_enable_x64', True)
from jax.scipy.linalg import solve_triangular
import numpy as np
from cyipopt import CyIpoptEvaluationError

import fiml.auxiliaries as aux
import fiml.fiml as fiml
from fiml.boipopt import BO_IPOPT


def prior_factor(C_theta, N):
    """Expand the covariance formats supported by fiml.cost_function."""
    C = jnp.asarray(C_theta, dtype=jnp.float64)
    if C.ndim == 0:
        C = C * jnp.eye(N)
    elif C.ndim == 1:
        C = jnp.diag(jnp.broadcast_to(C, (N,)))
    if C.shape != (N, N):
        raise ValueError('Prior covariance dimensions do not match theta.')
    aux.check_covariance_matrix(C)
    L = jnp.linalg.cholesky(C)
    if not bool(jnp.all(jnp.isfinite(L))):
        raise ValueError('Prior covariance must be positive definite.')
    return L


def prior_training_data(FIML, theta_prior, L, m):
    """Evaluate J for already-converged prior solves without solving again."""
    prior, exp, cost = FIML.prior, FIML.exp_data, FIML.cost
    # SamplingResult stores theta as columns and solution samples on axis 2.
    X = solve_triangular(L, prior.theta - theta_prior[:, None], lower=True).T
    d = exp.solution.ravel(order='C')

    def objective(theta, solution):
        probes = aux.sample_solution(solution, x_mesh=prior.x, t_mesh=prior.t,
                                     x_probes=exp.x, t_probes=exp.t)
        # Same cost convention as fiml.cost_function; no extra PDE solves.
        return fiml.cost_function(
            theta, d, lambda _: (probes.ravel(order='C'), True),
            cost.C_data, cost.C_theta, theta_prior, cost.W_reg
        )[0]

    y = jax.vmap(objective, in_axes=(1, 2))(prior.theta, prior.solution)
    valid = (jnp.all(jnp.isfinite(X), axis=1) & jnp.isfinite(y)
             & jnp.all(jnp.abs(X) <= m, axis=1))
    return X[valid], y[valid]


def minimise_FIML_BO_IPOPT(FIML, cost_and_jacobian, *, seed,
                           m=3.0, reuse_prior_samples=True,
                           N0=10, Nc=1000, Nbc=1, K=10,
                           l=None, alpha=0.1, xi=0.01, tol=1e-6,
                           max_iter=500, max_attempts=20, grad_tol=1e-5,
                           normalize_y=True):
    """Return an OptimizeResult in physical theta coordinates, not z."""
    theta_prior = jnp.asarray(FIML.cost.theta_prior, dtype=jnp.float64).ravel()
    N = theta_prior.size
    if not all(np.isfinite(v) and v > 0 for v in (m, tol, grad_tol)):
        raise ValueError('m, tol and grad_tol must be finite and positive.')
    L = prior_factor(FIML.cost.C_theta, N)
    if l is None:
        l = float(m * np.sqrt(N / 3))

    # IPOPT is outside JAX; keep the existing compiled forward-mode derivative.
    num_cost, num_joint = 0, 0

    def f(z):
        nonlocal num_cost
        num_cost += 1
        cost, success = FIML.cost(theta_prior + L @ jnp.asarray(z))
        if not bool(success) or not bool(jnp.isfinite(cost)):
            raise CyIpoptEvaluationError('Invalid FIML objective evaluation.')
        return float(cost)

    def joint(z):
        nonlocal num_joint
        num_joint += 1
        cost, grad, success = cost_and_jacobian(theta_prior + L @ jnp.asarray(z))
        grad_z = L.T @ grad
        valid = (success
                 & jnp.isfinite(cost)
                 & jnp.all(jnp.isfinite(grad))
                 & jnp.all(jnp.isfinite(grad_z))
                 & jnp.isfinite(jnp.linalg.norm(grad))
                 & jnp.isfinite(jnp.linalg.norm(grad_z))
                 )
        if not bool(valid):
            raise CyIpoptEvaluationError('Invalid FIML objective/gradient evaluation')
        return float(cost), np.asarray(grad_z, dtype=float)

    X0, y0 = None, None
    if reuse_prior_samples:
        X0, y0 = prior_training_data(FIML, theta_prior, L, m)
        if len(X0) == 0:
            raise ValueError('No valid prior samples inside BO bounds; expand m.')
        print(f'Reusing {len(X0)} valid prior samples for BO (no new PDE solves).')
    else:
        # Select valid initial observations from a finite random budget.
        X, y = [], []
        key = jax.random.key(seed)
        for z in jax.random.uniform(key, (max(10*N0, N0), N), minval=-m, maxval=m):
            try:
                value = f(z)
            except CyIpoptEvaluationError:
                continue
            X.append(z)
            y.append(value)
            if len(X) == N0:
                break
        if len(X) < N0:
            raise ValueError('Too few valid random initial points for BO.')
        X0, y0 = jnp.stack(X), jnp.asarray(y)
        # Separate the random stream for the candidate generation.
        seed = int(jax.random.bits(jax.random.fold_in(key, 1), (), dtype=jnp.uint32))

    margin = max(1e-6, 10 * tol)
    def accept_solution(sol):
        nonlocal num_joint
        z = jnp.asarray(sol.x)
        if bool(jnp.any(m - jnp.abs(z) <= margin)):
            return False
    
        theta = theta_prior + L @ z
        cost, grad, success = cost_and_jacobian(theta)
        num_joint += 1
        grad_norm = jnp.linalg.norm(grad)
        valid = (success
                 & jnp.isfinite(cost)
                 & jnp.all(jnp.isfinite(grad))
                 & jnp.isfinite(grad_norm)
                 & (grad_norm <= grad_tol))
        return bool(valid)

    opt = BO_IPOPT(f, bounds=[(-m, m)] * N, fun_and_jac=joint,
               use_jax=False, X0=X0, y0=y0, Nc=Nc, Nbc=Nbc, K=K,
               N0=N0, l=l, alpha=alpha, xi=xi, tol=tol,
               max_iter=max_iter, max_attempts=max_attempts,
               normalize_y=normalize_y, seed=seed,
               accept_solution=accept_solution)

    if opt.fun > float(jnp.min(y0)) + 1e-8:
        aux.warning('BO-IPOPT returned a cost higher than the best initial '
                    'training observation. Additional local searches are recommended.'
                    )

    z = jnp.asarray(opt.x)
    theta = theta_prior + L @ z
    # Preserve the original, unconstrained Laplace-posterior interpretation.
    # A bound-active minimizer is not a suitable MAP for that calculation.
    margin = max(1e-6, 10 * tol)
    if bool(jnp.any(m - jnp.abs(z) <= margin)):
        raise RuntimeError('BO-IPOPT MAP is at an artificial bound; expand m and rerun.')
    cost, grad, success = cost_and_jacobian(theta)
    num_joint += 1
    grad_z = L.T @ grad
    if (not bool(success) or not bool(jnp.isfinite(cost))
            or not bool(jnp.all(jnp.isfinite(grad)))
            or not bool(jnp.isfinite(jnp.linalg.norm(grad)))
            or not bool(jnp.isfinite(jnp.linalg.norm(grad_z)))
            or float(jnp.linalg.norm(grad)) > grad_tol):
        raise RuntimeError('Final MAP failed forward/gradient validation; check scaling/tolerance.')
    # CyIPOPT does not return the objective gradient in OptimizeResult.
    opt.z = np.asarray(z)
    opt.x = np.asarray(theta)
    opt.fun = float(cost)
    opt.jac = np.asarray(grad)
    opt.bo_history = opt.history
    opt.N_cost_only = num_cost
    opt.N_joint = num_joint
    opt.bo_seed = seed
    for record in opt.local_results:
        record['theta_initial'] = np.asarray(theta_prior + L @ record['x_initial'])
        if 'x_final' in record:
            record['theta_final'] = np.asarray(theta_prior + L @ record['x_final'])
    return opt
