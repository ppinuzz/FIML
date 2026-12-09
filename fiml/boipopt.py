#!/usr/bin/env python3
"""
Test BO-IPOPT algorithm.

References
----------
    [1]. Loukas Kyriakidis, Miguel Alfonso Mendez, Martin Bähr - A hybrid 
        algorithm based on Bayesian optimization and Interior Point OPTimizer  
        for optimal operation of energy conversion systems, Energy 312 (2024) 
        133416, DOI: 10.1016/j.energy.2024.133416

@author: Andrea Pinardi <andrea.pinardi@polimi.it>
"""

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from jax.scipy.stats import norm
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from cyipopt import minimize_ipopt, CyIpoptEvaluationError
from collections import Counter


@jax.jit
def expected_improvement(mu, sigma, u_GPR, xi):
    # expected improvement
    # EI = (u_hat(x^+) - mu(x) - xi) * Phi(Z) + sigma(x) * phi(Z)    if sigma(x) > 0
    #    = 0                                                         if sigma(x) = 0
    # where
    # Z = I / sigma(x)  if sigma(x) > 0
    #   = 0             if sigma(x) = 0
    delta = u_GPR - mu - xi
    Z = delta / jnp.where(sigma > 0, sigma, 1.0)
    EI = jnp.where(sigma > 0, delta * norm.cdf(Z) + sigma * norm.pdf(Z), 0.0)
    return EI


# single '*' forces all following arguments to be specified ONLY as keyword
# arguments, not as positional or keyword arguments
def BO_IPOPT(f, bounds, g=None, h=None, jac=None, jac_g=None, jac_h=None,
             *, use_jax=True, fun_and_jac=None, X0=None, y0=None,
             accept_solution=None,
             normalize_y=False, max_iter=500, max_attempts=None,
             N0=10, Nc=1000, Nbc=2, K=20,
             l=1.5, alpha=0.1, xi=0.01, lam=100.0, rho=100.0,
             seed=42, tol=1e-6, eps=1e-7, feas_tol=1e-6, verbose=True):
    """
    Minimise a potentially non-convex constrained objective function using
    the hybrid Bayesian Optimisation-IPOPT (BO-IPOPT) algorithm [1]_.

    Solve the optimisation problem

        min_x f(x)

    subject to

        g(x) <= 0
        h(x)  = 0
        lb   <= x <= ub

    where x is an N-dimensional vector of optimisation variables.

    Bayesian optimisation is used to explore the parameter space and
    identify promising starting points for local optimisation. Gaussian
    process regression (GPR) is used to construct a surrogate of the
    penalised objective function, while the Expected Improvement (EI)
    acquisition function is used to rank randomly generated candidates.

    IPOPT performs local constrained optimisations starting from the
    candidates with the highest EI. The resulting local optima are added
    to the GPR training dataset at each outer iteration.

    Parameters
    ----------
    f : callable
        Objective function to minimise, with signature f(x), where x has
        shape (N,). Must return a scalar.

        If use_jax is True, the function must be JAX-traceable. If jac is
        not provided, its gradient is evaluated automatically using
        jax.value_and_grad.

    bounds : array_like, shape (N, 2)
        Lower and upper bounds of each optimisation variable. The i-th
        row contains (lb_i, ub_i).

        All bounds must be finite and satisfy lb_i < ub_i.

    g : callable or None, optional
        Inequality constraint function, with signature g(x), returning
        a scalar or an array of shape (Ng,).

        The constraints are defined according to the convention

            g_i(x) <= 0,    i = 1, ..., Ng.

        If None, no inequality constraints are imposed. The default is
        None.

    h : callable or None, optional
        Equality constraint function, with signature h(x), returning
        a scalar or an array of shape (Nh,).

        The constraints are defined as

            h_i(x) = 0,    i = 1, ..., Nh.

        If None, no equality constraints are imposed. The default is
        None.

    jac : callable or None, optional
        Gradient of the objective function, with signature jac(x),
        returning an array of shape (N,).

        If None, the gradient is evaluated using JAX automatic
        differentiation when use_jax is True, or finite differences
        otherwise.

        Must be None when fun_and_jac is provided.
        The default is None.

    jac_g : callable or None, optional
        Jacobian of the inequality constraint function, with signature
        jac_g(x), returning an array of shape (Ng, N), where

            jac_g[i, j] = dg_i / dx_j.

        If None, the Jacobian is evaluated using jax.jacrev when
        use_jax is True, or finite differences otherwise.
        The default is None.

    jac_h : callable or None, optional
        Jacobian of the equality constraint function, with signature
        jac_h(x), returning an array of shape (Nh, N), where

            jac_h[i, j] = dh_i / dx_j.

        If None, the Jacobian is evaluated using jax.jacrev when
        use_jax is True, or finite differences otherwise.
        The default is None.

    use_jax : bool, optional
        Whether to use JAX automatic differentiation for missing
        derivatives and JIT compilation of the objective and constraint
        functions.

        If True, f, g and h must be JAX-traceable, pure functions.
        Explicitly supplied derivative functions take precedence over
        automatic differentiation.

        If False, ordinary numerical Python functions can be supplied.
        Missing derivatives are evaluated using finite differences.

        This option does not disable the use of JAX for random sampling,
        expected improvement or other internal array operations.
        The default is True.

    fun_and_jac : callable or None, optional
        Joint objective and gradient evaluation function, with signature
        fun_and_jac(x), returning the tuple

            (f(x), grad_f(x)),

        where f(x) is a scalar and grad_f(x) has shape (N,).

        Useful when evaluating the objective function and its gradient
        simultaneously is computationally more efficient than evaluating
        them separately, e.g. when both require the solution of a
        governing equation.

        If provided, jac must be None and use_jax must be False.
        The default is None.

    X0 : array_like of shape (N0_actual, N) or None, optional
        Initial GPR training points. Each row represents a point in the
        optimisation space.

        If None, N0 points are sampled uniformly within bounds.

        If provided, all points must be finite and lie within bounds.
        The number of rows determines the actual number of initial
        training points, independently of N0.
        The default is None.

    y0 : array_like of shape (N0_actual,) or None, optional
        PENALISED objective function values associated with the initial
        training points X0.

        If None, the penalised objective function is evaluated at each
        initial training point.

        If provided, X0 must also be provided, and all values must be
        finite. This allows previously calculated objective function
        values to be reused without additional function evaluations.
        The default is None.

    normalize_y : bool, optional
        Whether to normalise the GPR training targets by subtracting
        their mean and dividing by their standard deviation.

        The GPR predictions are subsequently transformed back to the
        original objective function scale.

        This option affects only the construction of the surrogate
        model, not the objective function minimised by IPOPT.
        The default is False.

    max_iter : int, optional
        Maximum number of internal IPOPT iterations allowed for each
        local optimisation. Must be strictly positive.

        This is independent of the number of BO outer iterations K.
        The default is 500.

    max_attempts : int or None, optional
        Maximum number of candidate starting points considered for
        local optimisation during each BO outer iteration.

        Candidates are considered in decreasing order of expected
        improvement until Nbc successful and feasible local solutions
        have been obtained or the maximum number of attempts has been
        reached.

        If None, all Nc candidates may be considered.
        Otherwise, max_attempts must be greater than or equal to Nbc.
        The default is None.

    N0 : int, optional
        Number of initial points sampled uniformly within the
        optimisation domain to construct the initial GPR training
        dataset.

        Ignored as a sample count if X0 is provided, but must still
        be strictly positive.
        The default is 10.

    Nc : int, optional
        Number of candidate points sampled uniformly within the
        optimisation domain at each BO outer iteration.

        The expected improvement is evaluated at all Nc candidates
        using the GPR surrogate, without evaluating the actual
        objective function.

        Must be greater than or equal to Nbc.
        The default is 1000.

    Nbc : int, optional
        Number of successful and feasible local optimisations required
        at each BO outer iteration.

        The candidates with the highest expected improvement are used
        as starting points. If a local optimisation fails, the next
        highest-ranked candidate is considered.

        Must satisfy 0 < Nbc <= Nc.
        The default is 2.

    K : int, optional
        Number of BO outer iterations. Must be strictly positive.

        Upon successful completion, a total of K * Nbc successful
        local optimisations have been performed, excluding failed
        attempts.
        The default is 20.

    l : float or array_like of shape (N,), optional
        Length scale of the Gaussian radial basis function (RBF)
        covariance kernel used in GPR.

        For an isotropic kernel,

            k(x, x') = exp(-||x - x'||^2 / (2*l^2)).

        If a scalar is provided, the same length scale is used for
        every optimisation variable (isotropic kernel).

        If an array of shape (N,) is provided, a different length
        scale is used for each variable (anisotropic kernel).

        The length scales must be strictly positive and are kept
        fixed throughout the optimisation.
        The default is 1.5.

    alpha : float, optional
        Nonnegative diagonal regularisation parameter of the GPR
        covariance matrix.

        The regularised training covariance matrix is

            K_reg = K_train + alpha * I,

        where K_train is the covariance matrix evaluated at the
        training points and I is the identity matrix.

        If normalize_y is True, alpha acts on the covariance matrix
        associated with the normalised training targets.

        The parameter is kept fixed throughout the optimisation.
        The default is 0.1.

    xi : float, optional
        Exploration parameter of the Expected Improvement acquisition
        function.

        Controls the balance between exploration of regions with
        high predictive uncertainty and exploitation of regions with
        low predicted objective values.

        Larger nonnegative values generally favour exploration.
        Expressed in the units of the objective function, including
        when normalize_y is True.
        The default is 0.01.

    lam : float or array_like of shape (Ng,), optional
        Nonnegative penalty weights associated with the inequality
        constraints in the penalised objective function used for
        Bayesian optimisation.

        The corresponding penalty term is

            sum_i lam_i * max(0, g_i(x))^2.

        If a scalar is provided, the same penalty weight is applied
        to every inequality constraint.

        Ignored if g is None.
        The default is 100.0.

    rho : float or array_like of shape (Nh,), optional
        Nonnegative penalty weights associated with the equality
        constraints in the penalised objective function used for
        Bayesian optimisation.

        The corresponding penalty term is

            sum_i rho_i * h_i(x)^2.

        If a scalar is provided, the same penalty weight is applied
        to every equality constraint.

        Ignored if h is None.
        The default is 100.0.

    seed : int, optional
        Seed used to initialise the JAX pseudo-random number generator
        for the initial sampling and candidate generation.

        Allows the random sampling procedure to be reproduced.
        The default is 42.

    tol : float, optional
        Desired convergence tolerance of the IPOPT local optimiser.

        This tolerance refers to IPOPT's overall scaled optimality
        error, rather than solely to the norm of the objective
        function gradient.

        It is independent of the feasibility tolerance feas_tol.
        The default is 1e-6.

    eps : float, optional
        Step size used for the numerical approximation of derivatives
        through finite differences when the corresponding derivative
        functions are not provided.

        The default is 1e-7.

    feas_tol : float, optional
        Absolute feasibility tolerance used to accept or reject the
        solutions returned by IPOPT.

        A local solution x_star is considered feasible if

            lb_i - feas_tol <= x_star_i <= ub_i + feas_tol,
            g_i(x_star) <= feas_tol,
            abs(h_i(x_star)) <= feas_tol,

        for all optimisation variables and applicable constraints.

        The feasibility check is performed independently of IPOPT's
        internal convergence criteria.
        The default is 1e-6.

    verbose : bool, optional
        Whether to print the best objective function value found
        after each BO outer iteration.
        The default is True.

    Returns
    -------
    best : scipy.optimize.OptimizeResult
        Result of the successful and feasible local IPOPT optimisation
        yielding the lowest objective function value.

        The initial GPR training points are not considered when
        selecting the returned solution.

        In addition to the attributes returned by
        cyipopt.minimize_ipopt, the result contains the following
        attributes:

        history : numpy.ndarray, shape (K,)
            Best objective function value found at the end of each
            BO outer iteration. The sequence is monotonically
            non-increasing.

        local_results : list of dict
            Results of all attempted local optimisations, including
            unsuccessful and rejected solutions.

            Each dictionary contains the following entries:

            iteration : int
                BO outer iteration number, starting from 1.
            x_initial : numpy.ndarray, shape (N,)
                Initial guess supplied to IPOPT.
            EI : float
                Expected improvement of the initial guess.
            accepted : bool
                Whether the local solution was accepted and added
                to the GPR training dataset.
            x_final : numpy.ndarray, shape (N,)
                Final solution returned by IPOPT.
            fun : float
                Objective function value at the final solution.
            success : bool
                Convergence flag returned by IPOPT.
            status : int
                IPOPT termination status.
            message : str
                IPOPT termination or evaluation error message.
            nit : int
                Number of internal IPOPT iterations.
            nfev : int
                Number of objective function evaluations reported
                by IPOPT.
            njev : int
                Number of gradient evaluations reported by IPOPT.

            Entries associated with the final solution and optimiser
            diagnostics may be absent if an evaluation exception
            occurred during the local optimisation.

        N0_actual : int
            Actual number of initial GPR training points.

        Note that the standard optimiser attributes nit, nfev and njev
        refer only to the best local optimisation, not to the entire
        BO-IPOPT procedure.

    Raises
    ------
    ValueError
        If the optimisation bounds are invalid or non-finite, the
        sampling or iteration budgets are inconsistent, the penalty
        weights are negative, incompatible differentiation options
        are supplied, or the initial GPR training dataset is invalid.

    TypeError
        If jac, jac_g or jac_h is neither a callable nor None.

    RuntimeError
        If fewer than Nbc successful and feasible local solutions are
        obtained within the available candidate budget during a BO
        outer iteration.

    CyIpoptEvaluationError
        May propagate if an invalid objective evaluation occurs during
        the construction of the initial GPR training dataset.

        Evaluation errors raised during local IPOPT optimisations are
        handled internally by IPOPT or by skipping the corresponding
        candidate.

    See Also
    --------
    expected_improvement : Evaluate the Expected Improvement acquisition
        function.
    cyipopt.minimize_ipopt : Solve a constrained nonlinear optimisation
        problem using IPOPT.
    sklearn.gaussian_process.GaussianProcessRegressor : Gaussian process
        regression.
    jax.value_and_grad : Simultaneous evaluation of a scalar function
        and its gradient.
    jax.jacrev : Reverse-mode automatic differentiation of Jacobians.

    Notes
    -----
    Bayesian optimisation is performed using the penalised objective
    function

        u(x) = f(x)
               + sum_i lam_i * max(0, g_i(x))^2
               + sum_i rho_i * h_i(x)^2.

    IPOPT, on the other hand, minimises the original objective function
    f(x) while enforcing the constraints explicitly.

    The expected improvement at a candidate point x is calculated as

        EI(x) = delta(x) * Phi(Z) + sigma(x) * phi(Z),

    where

        delta(x) = u_hat(x_best) - mu(x) - xi,
        Z = delta(x) / sigma(x),

    and mu(x) and sigma(x) are the predictive mean and standard
    deviation of the GPR surrogate, respectively. Phi and phi denote
    the cumulative distribution function and probability density
    function of the standard normal distribution, respectively.

    The reference value u_hat(x_best) is the GPR prediction at the
    training point with the lowest observed objective value.

    If sigma(x) is zero, the expected improvement is set to zero.

    At each BO outer iteration, Nbc successful and feasible local
    optima are added to the GPR training dataset. The dataset is
    updated using the local optima and their corresponding objective
    function values, rather than the starting points of the local
    optimisations.

    The number of training points available at the end of the k-th
    completed outer iteration is therefore

        N_train = N0_actual + k * Nbc.

    The GPR hyperparameters are prescribed by the user and are not
    optimised during the BO-IPOPT procedure.

    IPOPT uses a limited-memory quasi-Newton approximation of the
    Hessian of the Lagrangian. Explicit second derivatives of the
    objective and constraint functions are not required.

    Objective and constraint functions may be evaluated at infeasible
    points during initial sampling and local optimisation. Therefore,
    they should be defined wherever such evaluations may occur, or
    communicate numerical failures through an appropriate evaluation
    exception.

    BO-IPOPT combines global exploration with local optimisation,
    but does not guarantee that the global minimum is found.

    References
    ----------
    .. [1] L. Kyriakidis, M. A. Mendez, M. Bähr,
           "A hybrid algorithm based on Bayesian optimization and
           Interior Point OPTimizer for optimal operation of energy
           conversion systems",
           Energy, Vol. 312, 2024, 133416.
           https://doi.org/10.1016/j.energy.2024.133416

    Examples
    --------
    Minimise an unconstrained Rastrigin function using JAX automatic
    differentiation:

    >>> import jax.numpy as jnp
    >>> def f(x):
    ...     return 10*x.size + jnp.sum(
    ...         x**2 - 10*jnp.cos(2*jnp.pi*x)
    ...     )
    >>> result = BO_IPOPT(
    ...     f,
    ...     bounds=[(-5, 5)] * 2,
    ...     use_jax=True,
    ...     verbose=False
    ... )

    Solve the same problem with an additional inequality constraint:

    >>> def g(x):
    ...     return jnp.sum(x) - 1
    >>> result = BO_IPOPT(
    ...     f,
    ...     bounds=[(-5, 5)] * 2,
    ...     g=g,
    ...     verbose=False
    ... )

    Supply a joint objective and gradient evaluation function:

    >>> def joint(x):
    ...     return jnp.sum(x**2), 2*x
    >>> result = BO_IPOPT(
    ...     lambda x: jnp.sum(x**2),
    ...     bounds=[(-5, 5)] * 2,
    ...     fun_and_jac=joint,
    ...     use_jax=False,
    ...     verbose=False
    ... )

    Reuse a previously calculated initial GPR training dataset:

    >>> X0 = jnp.array([[1., 2.], [-1., 1.], [2., -2.]])
    >>> y0 = jnp.sum(X0**2, axis=1)
    >>> result = BO_IPOPT(
    ...     lambda x: jnp.sum(x**2),
    ...     bounds=[(-5, 5)] * 2,
    ...     X0=X0,
    ...     y0=y0,
    ...     verbose=False
    ... )
    """
    # INPUT VALIDATION
    bounds = jnp.asarray(bounds, dtype=float)
    if (bounds.ndim != 2 or bounds.shape[1] != 2 or len(bounds) == 0
            or not jnp.isfinite(bounds).all()
            or jnp.any(bounds[:, 0] >= bounds[:, 1])):
        raise ValueError('Specify finite (lower, upper) bounds for each variable')
    if not (N0 > 0 and K > 0 and Nc >= Nbc > 0):
        raise ValueError('Require N0 > 0, K > 0 and Nc >= Nbc > 0')
    if jnp.any(jnp.asarray(lam) < 0) or jnp.any(jnp.asarray(rho) < 0):
        raise ValueError('Penalty weights must be nonnegative')
    # algorithm attempts to obtain Nbc successful local optimizations during 
    # each outer iteration => make sure there are AT LEAST Nbc permitted attempts
    if max_iter <= 0 or (max_attempts is not None and max_attempts < Nbc):
        raise ValueError('Invalid local search budget')
    # optimiser can obtain the gradient in 4 ways:
    #   1) Automatic differentiation:    use_jax=True, jac=None, fun_and_jac=None
    #   2) User-defined gradient:        use_jax=True/False, jac=Callable, fun_and_jac=None
    #   3) Finite differences:           use_jax=False, jac=None, fun_and_jac=None
    #   4) Joint objective and gradient: use_jax=False, jac=None, fun_and_jac=Callable
    if fun_and_jac is not None and (jac is not None or use_jax):
        raise ValueError('Joint callback requires jac=None and use_jax=False')

    lb, ub = bounds.T
    key = jax.random.PRNGKey(seed)

    if any(d is not None and not callable(d) for d in (jac, jac_g, jac_h)):
        raise TypeError('Derivatives must be callables or None')

    # Compile once, outside the BO loop. IPOPT receives NumPy data.
    if use_jax:
        if jac is None:
            value_grad = jax.jit(jax.value_and_grad(f))

            def local_f(x):
                value, grad = value_grad(x)
                return float(value), np.asarray(grad, dtype=float)

            jac = True  # cyipopt caches the joint (value, gradient) result

        f = jax.jit(f)
        if g is not None:
            if jac_g is None:
                jac_g = jax.jit(jax.jacrev(g))
            g = jax.jit(g)
        if h is not None:
            if jac_h is None:
                jac_h = jax.jit(jax.jacrev(h))
            h = jax.jit(h)

    if fun_and_jac is not None:
        local_f = fun_and_jac
        jac = True

    if jac is not True:
        def local_f(x):
            return float(f(x))

        if jac is not None:
            user_jac = jac
            jac = lambda x: np.asarray(user_jac(x), dtype=float)

    # BO uses the penalized objective; IPOPT uses the original objective.
    def u(x):
        value = float(f(x))
        if g is not None:
            value += jnp.sum(jnp.asarray(lam) * jnp.maximum(jnp.asarray(g(x)), 0)**2)
        if h is not None:
            value += jnp.sum(jnp.asarray(rho) * jnp.asarray(h(x))**2)
        return float(value)

    # cyipopt follows the SciPy convention: inequalities >= 0.
    constraints = []
    if g is not None:
        con = {'type': 'ineq', 'fun': lambda x: -np.atleast_1d(np.asarray(g(x)))}
        if jac_g is not None:
            con['jac'] = lambda x: -np.atleast_2d(np.asarray(jac_g(x)))
        constraints.append(con)
    if h is not None:
        con = {'type': 'eq', 'fun': lambda x: np.atleast_1d(np.asarray(h(x)))}
        if jac_h is not None:
            con['jac'] = lambda x: np.atleast_2d(np.asarray(jac_h(x)))
        constraints.append(con)

    options = {'print_level': 0,
               'sb': 'yes',
               'eps': eps,
               'hessian_approximation': 'limited-memory',
               # n. of internal iterations performed by each local IPOPT search
               'max_iter': max_iter,
               # disables IPOPT's alternative acceptable-level termination 
               # criterion (IPOPT can otherwise terminate when a less stringent 
               # convergence criterion has been satisfied for a prescribed 
               # number of iterations)
               'acceptable_iter': 0,
               # disables the initial relaxation of the user-specified 
               # optimization bounds
               'bound_relax_factor': 0.0
               }

    # Initial random sampling and Gaussian process
    # 3 available initialisation strategies:
    #   1) Generate new points and evaluate the objective: X0=None, y0=None
    #   2) Use supplied points and evaluate the objective: X0 given, y0=None
    #   3) Use the complete existing dataset: X0 given, y0 given
    # 3rd option is useful for FIML: reuse the dataset rather than recreating 
    # it on the fly
    if X0 is None:
        if y0 is not None:
            raise ValueError('y0 requires X0')
            
        key, subkey = jax.random.split(key)
        X = jax.random.uniform(subkey, (N0, len(bounds)), minval=lb, maxval=ub)
    else:
        X = jnp.asarray(X0, dtype=float)
    
    if (X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != len(bounds)
        or not jnp.isfinite(X).all() or jnp.any(X < lb) or jnp.any(X > ub)):
        raise ValueError('Invalid or out-of-bounds initial training points')
    
    if y0 is None:
        y = jnp.array([u(x) for x in (X if use_jax else np.array(X))])
    else:
        y = jnp.asarray(y0, dtype=float)
    
    if y.shape != (len(X),) or not jnp.isfinite(y).all():
        raise ValueError('Invalid initial penalized objective values')

    # normalize_y=True  scikit-learn internally standardizes the training targets
    gp = GaussianProcessRegressor(kernel=RBF(l), alpha=alpha, optimizer=None,
                                  normalize_y=normalize_y)
    best = None
    history = []
    local_results = []
    for k in range(K):
        gp.fit(np.asarray(X), np.asarray(y))
        key, subkey = jax.random.split(key)
        candidates = jax.random.uniform(subkey, (Nc, len(bounds)), minval=lb, maxval=ub)
        mu, sigma = gp.predict(np.asarray(candidates), return_std=True)
        reference = gp.predict(np.asarray(X[y.argmin()][None, :]))[0]
        ei = expected_improvement(mu, sigma, reference, xi)

        accepted = 0
        # limit number of local optimisation to the first max_attempts 
        # highest-rankec candidates
        indices = np.asarray(jnp.argsort(ei)[::-1])[:max_attempts]
        for i in indices:
            x_initial = np.array(candidates[i])
            record = {'iteration': k + 1,
                      'x_initial': x_initial.copy(),
                      'EI': float(ei[i]),
                      # success: IPOPT converged
                      # accepted: IPOPT converged AND the additional feasibility
                      # checks didn't discard the solution
                      'accepted': False
                      }
            local_results.append(record)
        if verbose:
            print(f'\nBO iteration {k+1}/{K}, '
                  f'local attempt {len(local_results)}')
            print(f'Expected improvement: {record["EI"]:.6e}')
            print(f'Initial guess: {x_initial}')
        
        try:
            sol = minimize_ipopt(local_f, x_initial, jac=jac,
                                 bounds=np.asarray(bounds),
                                 constraints=constraints, tol=tol,
                                 options=options.copy())
        
        except CyIpoptEvaluationError as exc:
            record['message'] = str(exc)
            record['rejection_reason'] = 'Evaluation exception'
        
            if verbose:
                print(f'Local optimisation failed: {exc}')
        
            continue
        
        record.update(x_final=np.asarray(sol.x).copy(), fun=float(sol.fun),
                      success=bool(sol.success), status=int(sol.status),
                      message=str(sol.message), nit=int(sol.nit),
                      nfev=int(sol.nfev), njev=int(sol.njev))
        
        x_star, f_star = sol.x, float(sol.fun)
        
        if verbose:
            print(f'IPOPT success     : {sol.success}')
            print(f'IPOPT status      : {sol.status}')
            print(f'IPOPT message     : {sol.message}')
            print(f'IPOPT iterations  : {sol.nit}')
            print(f'Objective value   : {f_star:.8e}')
            print(f'Final coefficients: {x_star}')
        
        reason = None
        
        if not sol.success:
            reason = f'IPOPT did not converge: {sol.message}'
        
        elif not jnp.isfinite(x_star).all():
            reason = 'Non-finite coefficients'
        
        elif not jnp.isfinite(f_star):
            reason = 'Non-finite objective'
        
        elif jnp.any(x_star < lb - feas_tol):
            reason = 'Lower bound violated'
        
        elif jnp.any(x_star > ub + feas_tol):
            reason = 'Upper bound violated'
        
        try:
            if reason is None and g is not None:
                gv = jnp.asarray(g(x_star))
        
                if not jnp.isfinite(gv).all() or jnp.any(gv > feas_tol):
                    reason = 'Inequality constraints violated'
        
            if reason is None and h is not None:
                hv = jnp.asarray(h(x_star))
        
                if not jnp.isfinite(hv).all() or jnp.any(jnp.abs(hv) > feas_tol):
                    reason = 'Equality constraints violated'
        
            if reason is None and accept_solution is not None:
                if not accept_solution(sol):
                    reason = 'Additional solution validation failed'
        
        except CyIpoptEvaluationError as exc:
            reason = f'Validation evaluation failed: {exc}'
        
        if reason is not None:
            record['rejection_reason'] = reason
        
            if verbose:
                print(f'Local solution REJECTED: {reason}')
        
            continue
        
        if verbose:
            print('Local solution ACCEPTED')
            
            # Train on the local optimum, NOT on its initial guess
            X = jnp.vstack((X, x_star))
            y = jnp.append(y, f_star)
            if best is None or f_star < best.fun:
                best = sol

            accepted += 1
            record['accepted'] = True
            if accepted == Nbc:
                break

        if accepted < Nbc:
        
            rejected = Counter(
                record.get('rejection_reason', 'Unknown reason')
                for record in local_results
                if record['iteration'] == k + 1
                and not record['accepted']
            )
        
            report = '\n'.join(
                f'    {count:3d} : {reason}'
                for reason, count in rejected.items()
            )
        
            raise RuntimeError(
                f'Iteration {k+1}: only {accepted}/{Nbc} '
                'successful feasible IPOPT solutions.\n'
                f'Rejection summary:\n{report}'
            )

        history.append(float(best.fun))
        if verbose:
            print(f'Iteration {k + 1:3d}: best f = {best.fun:.8e}')

    best.history = np.asarray(history)
    best.local_results = local_results
    # actual number of initial GPR samples
    # after a complete successful execution
    #   N_train,final = N0_actual + K * N_bc
    best.N0_actual = len(X) - K * Nbc
    return best

