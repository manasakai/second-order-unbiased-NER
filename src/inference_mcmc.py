import os
import logging
import numpy as np
import multiprocess as mp

# Import module
from . import mcmc_convergence as mcmc

def IF_ESS_computation(x):
    # Compute Inefficiency Factor (IF) and Effective Sample Size (ESS) for a given time series
    return (mcmc.IF(x), mcmc.ESS(x))

def check_mcmc_convergence(MCMCsample, prior, K, m_list, theta_param_names, num_processes):
    # Check MCMC convergence using IF and ESS metrics

    # Initialize matrices to save data
    IF_mat = np.zeros((K, len(m_list), len(theta_param_names)))
    ESS_mat = np.zeros((K, len(m_list), len(theta_param_names)))

    # Prepare tasks for parallel processing
    tasks = []
    task_indices = []
    for m_index in range(len(m_list)):
        for theta_index in range(len(theta_param_names)):
            for k in range(K):
                tasks.append(MCMCsample[k, m_index, :, theta_index])
                task_indices.append((k, m_index, theta_index))

    # Run parallel computation
    with mp.Pool(processes=num_processes) as pool:
        results = pool.map(IF_ESS_computation, tasks)

    # Store results
    for i, (k, m_index, theta_index) in enumerate(task_indices):
        IF_mat[k, m_index, theta_index] = results[i][0]
        ESS_mat[k, m_index, theta_index] = results[i][1]
    
    minESS_index = np.unravel_index(np.argmin(ESS_mat), ESS_mat.shape)
    maxIF_index = np.unravel_index(np.argmax(IF_mat), IF_mat.shape)

    logging.info(f'For prior {prior}, ESS is minimized at k={minESS_index[0]}, '
          f'm={m_list[minESS_index[1]]}, parameter={theta_param_names[minESS_index[2]]}, '
          f'ESS={np.min(ESS_mat):.4f}')
    logging.info(f'For prior {prior}, IF is maximized at k={maxIF_index[0]}, '
          f'm={m_list[maxIF_index[1]]}, parameter={theta_param_names[maxIF_index[2]]}, '
          f'IF={np.max(IF_mat):.4f}')

    return IF_mat, ESS_mat

def compute_posterior_statistics(MCMCsample, prior, current_theta_true, K, m_list, theta_param_names, output_dir):
    # Compute posterior mean, bias, and MSE.

    logging.info(f"Computing posterior statistics for prior: {prior}")

    # Compute the posterior mean
    theta_hat = np.zeros((K, len(m_list), len(theta_param_names)))
    for k in range(K):
        for m_index, m in enumerate(m_list):
            for theta_index, theta in enumerate(theta_param_names):
                theta_hat[k, m_index, theta_index] = \
                    np.mean(MCMCsample[k, m_index, :, theta_index])

    # Save posterior means
    np.save(os.path.join(output_dir, f'theta_hat_{prior}.npy'), theta_hat)

    # Compute mean, bias and MSE of Bayes estimator
    theta_hat_mean = np.mean(theta_hat, axis=0)
    theta_hat_bias = theta_hat_mean - current_theta_true
    theta_hat_MSE = np.mean((theta_hat - current_theta_true)**2, axis=0)

    # Save as csv
    np.savetxt(os.path.join(output_dir, f'mean_{prior}.csv'), theta_hat_mean, delimiter=',')
    np.savetxt(os.path.join(output_dir, f'bias_{prior}.csv'), theta_hat_bias, delimiter=',')
    np.savetxt(os.path.join(output_dir, f'MSE_{prior}.csv'), theta_hat_MSE, delimiter=',')

    return theta_hat, theta_hat_mean, theta_hat_bias, theta_hat_MSE

def compute_coverage_probability(MCMCsample, prior, current_theta_true, m_list, theta_param_names, output_dir, alpha=0.95):
    # Compute coverage probability for credible intervals
    # alpha: confidence level (default: 0.95)

    # Calculate the lower and upper quantiles
    lower_quantile = (1 - alpha) / 2
    upper_quantile = 1 - lower_quantile

    # Compute the coverage probability for each parameter
    coverage_probability = np.zeros((len(m_list), len(theta_param_names)))

    for m_index, m in enumerate(m_list):
        for theta_index, theta in enumerate(theta_param_names):
            theta0 = current_theta_true[theta_index]
            theta_samples = MCMCsample[:, m_index, :, theta_index] # (K, N)-dimensional
            lower = np.quantile(theta_samples, lower_quantile, axis=1) # Compute lower quantile (K-dimensional)
            upper = np.quantile(theta_samples, upper_quantile, axis=1) # Compute upper quantile (K-dimensional)
            coverage = (theta0 >= lower) & (theta0 <= upper)  # Check coverage (K-dimensional)
            coverage_probability[m_index, theta_index] = np.mean(coverage)

    # Save as csv
    np.savetxt(os.path.join(output_dir, f'CoverageProbability_{prior}.csv'), coverage_probability, delimiter=',')
    return coverage_probability

def process_prior(prior, mcmc_samples_input_dir, inference_results_output_dir, current_theta_true, K, m_list, theta_param_names, num_processes):
    # Process inference for a single prior distribution

    logging.info(f"\n{'='*60}")
    logging.info(f"Processing prior: {prior}")
    logging.info(f"{'='*60}")

    # Load MCMC sample
    MCMCsample = np.load(os.path.join(mcmc_samples_input_dir, f'MCMCsample_{prior}.npy'))

    N = MCMCsample.shape[2] # Number of samples in each chain

    logging.info(f"Chain length (N): {N}")
    logging.info(f"MCMC sample shape: {MCMCsample.shape}")

    # Check MCMC convergence
    IF_mat, ESS_mat = check_mcmc_convergence(MCMCsample, prior, K, m_list, theta_param_names, num_processes)

    # Compute posterior statistics
    theta_hat, theta_hat_mean, theta_hat_bias, theta_hat_MSE = compute_posterior_statistics(
        MCMCsample, prior, current_theta_true, K, m_list, theta_param_names, inference_results_output_dir)

    # Compute coverage probability
    coverage_probability = compute_coverage_probability(
        MCMCsample, prior, current_theta_true, m_list, theta_param_names, inference_results_output_dir)

    logging.info(f"Completed processing for prior: {prior}")

    return {
        'IF_mat': IF_mat,
        'ESS_mat': ESS_mat,
        'theta_hat': theta_hat,
        'theta_hat_mean': theta_hat_mean,
        'theta_hat_bias': theta_hat_bias,
        'theta_hat_MSE': theta_hat_MSE,
        'coverage_probability': coverage_probability
    }

def run_inference(
    current_theta_true_inf,
    mcmc_samples_input_dir,
    inference_results_output_dir,
    priors_to_process,
    theta_param_names_list,
    K_datasets_inf,
    m_list_values,
    n_units,
    num_processes,
):

    logging.info("Starting MCMC posterior inference analysis...")

    # Dictionary to store all results
    all_results = {}

    # Process each prior distribution
    for prior in priors_to_process:
        try:
            results = process_prior(
                prior,
                mcmc_samples_input_dir,
                inference_results_output_dir,
                current_theta_true_inf,
                K_datasets_inf,
                m_list_values,
                theta_param_names_list,
                num_processes
            )
            all_results[prior] = results
        except Exception as e:
            logging.info(f"Error processing prior {prior}: {str(e)}")
            continue

    logging.info(f"\n{'='*60}")
    logging.info("MCMC posterior inference analysis completed!")
    logging.info(f"Results saved in folder: {inference_results_output_dir}")
    logging.info(f"{'='*60}")

    return all_results