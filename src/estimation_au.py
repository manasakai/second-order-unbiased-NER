import os
import logging
import numpy as np
import multiprocess as mp
from numpy.random import SeedSequence
from scipy import sparse
from scipy.stats import gamma

# Define the inverse of \bar{V} matrix
def Vbar_inv(rho, sigsq, n):
    iota_iota = np.ones((n, n))
    return (1 / sigsq) * (np.eye(n) - ((1 - rho) / n) * iota_iota)

# Define a function that conducts sampling from the truncated gamma distribution truncated on (0,1), using inverse transform sampling
def truncated_gamma_rvs(shape, scale, rg):
    gamma_dist = gamma(a=shape, scale=scale)
    F0 = gamma_dist.cdf(0)
    F1 = gamma_dist.cdf(1)
    c = F1 - F0
    U = rg.uniform(0, 1, size=1)
    return gamma_dist.ppf(F0 + c * U)

# Define the NER_Gibbs_au function
def NER_Gibbs_au(args):
    params, task_specific_seed = args
    k = params['k']
    m = params['m']
    current_theta_true = params['current_theta_true'] # Full theta_true
    input_data_dir = params['input_data_dir']
    n = params['n']
    N = params['N']
    warmup = params['warmup']

    rg = np.random.default_rng(task_specific_seed)

    # Load data for this k and m
    all_datasets_for_m = np.load(os.path.join(input_data_dir, f'data_m={m}.npy')) # shape (K, m*n, p+1), where first column is y
    data_for_k = all_datasets_for_m[k] # shape (m*n, p+1)

    y = data_for_k[:, 0]
    X = data_for_k[:, 1:]
    XT = X.T.copy()
    p = X.shape[1] # Number of predictors

    # Set initial values
    rho_temp = 0.5
    sigsq_temp = 2

    # Initialize the array to store samples
    theta_s = np.zeros((N, p+2))

    # Run the Gibbs sampler
    for t in range(warmup + N):

        # Sample beta from Gaussian distribution
        mat_temp = sparse.kron(np.eye(m), Vbar_inv(rho_temp, sigsq_temp, n), format='csr')
        cov =  np.linalg.inv(XT @ mat_temp @ X)
        mean = cov @ (y.T @ mat_temp @ X)
        beta_temp = rg.multivariate_normal(mean, cov)

        # Sample rho from truncated gamma distribution using inverse transform sampling
        mat_temp = sparse.kron(np.eye(m), np.ones((n, n)), format='csr')
        res_temp = y - X @ beta_temp # residual
        scale_denom = res_temp.T @ mat_temp @ res_temp # denominator of the scale parameter
        scale = 2 * n * sigsq_temp / scale_denom # scale parameter
        shape = m / 2 + 1 # shape parameter
        rho_temp = rho_temp = truncated_gamma_rvs(shape, scale, rg)

        # Sample sigsq_inv from Gamma distribution
        mat = np.eye(n, dtype=np.float64) - ((1 - rho_temp) / n) * np.ones((n, n))
        mat_temp = sparse.kron(np.eye(m), mat, format='csr')
        shape = n * m / 2 + 2 # shape parameter
        scale_denom = res_temp.T @ mat_temp @ res_temp # denominator of the scale parameter
        scale = 2 / scale_denom # scale parameter
        sigsq_inv_temp = rg.gamma(shape, scale)
        sigsq_temp = 1 / sigsq_inv_temp

        # Update tausq by substituting tausq = sigsq * (1 - rho) / (n * rho)
        tausq_temp = sigsq_temp * (1 - rho_temp) / (n * rho_temp)

        # Save results (without the warmup period)
        if t >= warmup:
            theta_s[t - warmup, :] = np.hstack([beta_temp, tausq_temp, sigsq_temp])

    # logging.info('m =', m, 'completed for iteration', k)

    # Return samples
    return theta_s

def gibbs_sampling_for_m_au(
    m, current_theta_true, input_data_dir, n,
    N, warmup, K, num_processes, base_seed_for_m
):
    base_params = {
        'm': m,
        'current_theta_true': current_theta_true,
        'input_data_dir': input_data_dir,
        'n': n,
        'N': N,
        'warmup': warmup
    }

    ss = SeedSequence(base_seed_for_m)
    child_seeds = ss.spawn(K)

    tasks = []
    for k in range(K):
        params_k = base_params.copy()
        params_k['k'] = k
        tasks.append((params_k, child_seeds[k]))

    with mp.Pool(processes=num_processes) as pool:
        results = pool.map(NER_Gibbs_au, tasks)

    return np.stack(results) # shape (K, N, p+2)

def run_estimation_au(
    current_theta_true, input_data_dir, output_mcmc_samples_dir,
    K, m_list, n, N, warmup, num_processes, global_seed_scenario_offset
):
    num_params = len(current_theta_true)
    # Initialize a matrix to save all samples: (K, num_m_values, N, num_params)
    sample_all = np.zeros((K, len(m_list), N, num_params))

    for i, m in enumerate(m_list):
        logging.info(f'  Estimation AU: Starting Gibbs sampling for m = {m}...')

        # Unique seed for this m value
        seed_for_this_m = global_seed_scenario_offset + m

        samples_for_m = gibbs_sampling_for_m_au(
            m, current_theta_true, input_data_dir, n,
            N, warmup, K, num_processes, seed_for_this_m
        )
        sample_all[:, i, :, :] = samples_for_m
        logging.info(f'  Estimation AU: Completed Gibbs sampling for m = {m}.')

    filename = 'MCMCsample_AU.npy'
    path = os.path.join(output_mcmc_samples_dir, filename)
    np.save(path, sample_all)
    logging.info(f'  Estimation AU: All MCMC samples saved to {path}')