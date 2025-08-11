# Import libraries
import os
import logging
import numpy as np
import multiprocess as mp
from numpy.random import SeedSequence

# Define the function to generate one dataset for a given k (simulation iteration)
def gen_data(args):
    params, task_specific_seed = args
    m = params['m']
    n = params['n']
    p = params['p']
    beta_true = params['beta_true']
    tausq_true = params['tausq_true']
    sigsq_true = params['sigsq_true']
    meanX = params['meanX']
    varX = params['varX']

    rg = np.random.default_rng(task_specific_seed)

    data = np.zeros((m*n, p+1))
    v = rg.normal(loc=0, scale=np.sqrt(tausq_true), size=(m, 1))  # random effects
    for i in range(m):
        X_i = rg.multivariate_normal(mean=meanX, cov=varX, size=n)
        epsilon_i = rg.normal(loc=0, scale=np.sqrt(sigsq_true), size=(n, 1))
        y_i = X_i @ beta_true.reshape(-1,1) + v[i] + epsilon_i

        for j in range(n):
            data[n*i+j, 1:] = X_i[j, :]
            data[n*i+j, 0] = y_i[j, 0]

    return data # shape (m*n, p+1)

def simulate_data_for_one_k(args):
    common_params, k_specific_seed, k = args # k is just for info if needed
    return gen_data((common_params, k_specific_seed))

def simulate_data_for_m(
    m, n, p, beta_true, tausq_true, sigsq_true,
    meanX, varX, K, num_processes, base_seed_for_m
):
    base_params = {
        'm': m,
        'n': n,
        'p': p,
        'beta_true': beta_true,
        'tausq_true': tausq_true,
        'sigsq_true': sigsq_true,
        'meanX': meanX,
        'varX': varX
    }

    ss = SeedSequence(base_seed_for_m)
    child_seeds = ss.spawn(K)

    tasks = []
    for k in range(K):
        tasks.append((base_params, child_seeds[k], k)) # Pass k for logging if needed

    with mp.Pool(processes=num_processes) as pool:
        results = pool.map(simulate_data_for_one_k, tasks)

    return np.stack(results) # shape (K, m*n, p+1)

def run_data_generation(
    output_data_dir, m_list, n, p, beta_true, tausq_true, sigsq_true,
    meanX, varX, K, num_processes, global_seed_scenario_offset
):
    # Generates and saves simulation datasets for each m in m_list.
    logging.info(f'Data Generation: K={K}, n={n}, p={p}')
    logging.info(f'beta_true={beta_true}, tausq_true={tausq_true}, sigsq_true={sigsq_true}')

    for m in m_list:
        logging.info(f' Generating data for m = {m}...')

        # Ensure a unique and reproducible seed for each m value across scenarios
        seed_for_this_m = global_seed_scenario_offset + m

        datasets_for_m = simulate_data_for_m(
            m, n, p, beta_true, tausq_true, sigsq_true,
            meanX, varX, K, num_processes, seed_for_this_m
        )

        output_filename = f'data_m={m}.npy'
        output_path = os.path.join(output_data_dir, output_filename)
        np.save(output_path, datasets_for_m)
        logging.info(f'  Saved data to {output_path}')

    logging.info('Data generation process completed.')