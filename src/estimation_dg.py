import os
import logging
import numpy as np
import multiprocess as mp
from numpy.random import SeedSequence


def NER_Gibbs_dg(args):
    params, task_specific_seed = args
    k = params['k']
    m = params['m']
    n = params['n']
    N = params['N']
    warmup = params['warmup']
    current_theta_true = params['current_theta_true'] # Full theta_true
    input_data_dir = params['input_data_dir']
    a_tau = params['a_tau']
    b_tau = params['b_tau']
    a_sigma = params['a_sigma']
    b_sigma = params['b_sigma']

    rg = np.random.default_rng(task_specific_seed)

    # Load data for this k and m
    all_datasets_for_m = np.load(os.path.join(input_data_dir, f'data_m={m}.npy')) # shape (K, m*n, p+1), where first column is y
    data_for_k = all_datasets_for_m[k] # shape (m*n, p+1)

    y = data_for_k[:, 0]
    X = data_for_k[:, 1:]
    XT = X.T.copy()
    p = X.shape[1] # Number of predictors
    XT_X_inv = np.linalg.inv(XT @ X)
    XT_X_inv_XT = XT_X_inv @ XT

    # Shape parameters of inverse gamma distributions
    shape_siginv = n * m / 2 + a_sigma
    shape_tauinv = m / 2 + a_tau

    # Set initial values
    vstar_temp = np.zeros(m*n)
    tausq_temp = 2
    sigsq_temp = 2
    xi_temp = sigsq_temp + n * tausq_temp

    # Initialize the array to store samples
    theta_s = np.zeros((N, p+2))

    # Run the Gibbs sampler
    for t in range(warmup + N):

        # Sample beta from Gaussian distribution
        cov = XT_X_inv / sigsq_temp
        mean = XT_X_inv_XT @ (y - vstar_temp)
        beta_temp = rg.multivariate_normal(mean, cov)

        # Sample v = (v_1, ..., v_m) jointly from Gaussian distribution
        var = sigsq_temp * tausq_temp / xi_temp
        scale = np.sqrt(var)
        v_temp = np.zeros(m)
        for i in range(m):
            y_i = y[n*i : n*(i+1)]
            x_i = X[n*i : n*(i+1), :]
            mean = np.sum(y_i - x_i @ beta_temp) * tausq_temp / xi_temp
            v_temp[i] = rg.normal(mean, scale)
        vstar_temp = np.kron(v_temp, np.ones(n))

        # Sample tausq_inv from Gamma distribution
        scale_denom = np.dot(v_temp, v_temp) + 2 * b_tau
        scale = 2 / scale_denom
        tausq_inv_temp = rg.gamma(shape_tauinv, scale)
        tausq_temp = 1 / tausq_inv_temp

        # Sample sigsq_inv from Gamma distribution
        ep_temp = y - X @ beta_temp - vstar_temp
        scale_denom = np.dot(ep_temp, ep_temp) + 2 * b_sigma
        scale = 2 / scale_denom
        sigsq_inv_temp = rg.gamma(shape_siginv, scale)
        sigsq_temp = 1 / sigsq_inv_temp

        # Update xi = sigsq + n * tausq
        xi_temp = sigsq_temp + n * tausq_temp

        # Save results (without the warmup period)
        if t >= warmup:
            theta_s[t - warmup, :] = np.hstack([beta_temp, tausq_temp, sigsq_temp])

    # logging.info('m =', m, 'completed for iteration', k)

    # Return samples
    return theta_s

def gibbs_sampling_for_m_dg(
    m, current_theta_true, input_data_dir, n,
    N, warmup, K, num_processes, base_seed_for_m,
    a_tau, b_tau, a_sigma, b_sigma
):
    base_params = {
        'm': m,
        'current_theta_true': current_theta_true,
        'input_data_dir': input_data_dir,
        'n': n,
        'N': N,
        'warmup': warmup,
        'a_tau': a_tau,
        'b_tau': b_tau,
        'a_sigma': a_sigma,
        'b_sigma': b_sigma
    }

    ss = SeedSequence(base_seed_for_m)
    child_seeds = ss.spawn(K)

    tasks = []
    for k in range(K):
        params_k = base_params.copy()
        params_k['k'] = k
        tasks.append((params_k, child_seeds[k]))

    with mp.Pool(processes=num_processes) as pool:
        results = pool.map(NER_Gibbs_dg, tasks)

    return np.stack(results) # shape (K, N, p+2)

def run_estimation_dg(
    current_theta_true, input_data_dir, output_mcmc_samples_dir,
    K, m_list, n, N, warmup, num_processes, global_seed_scenario_offset, a_tau, b_tau, a_sigma, b_sigma
):
    num_params = len(current_theta_true)
    # Initialize a matrix to save all samples: (K, num_m_values, N, num_params)
    sample_all = np.zeros((K, len(m_list), N, num_params))

    for i, m in enumerate(m_list):
        logging.info(f'  Estimation DG: Starting Gibbs sampling for m = {m}...')

        # Unique seed for this m value
        seed_for_this_m = global_seed_scenario_offset + m

        samples_for_m = gibbs_sampling_for_m_dg(
            m, current_theta_true, input_data_dir, n,
            N, warmup, K, num_processes, seed_for_this_m,
            a_tau, b_tau, a_sigma, b_sigma
        )
        sample_all[:, i, :, :] = samples_for_m
        logging.info(f'  Estimation DG: Completed Gibbs sampling for m = {m}.')

    filename = 'MCMCsample_DG.npy'
    path = os.path.join(output_mcmc_samples_dir, filename)
    np.save(path, sample_all)
    logging.info(f'  Estimation DG: All MCMC samples saved to {path}')
