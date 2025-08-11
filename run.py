import os
import time
import logging
import numpy as np
import multiprocess as mp

from src import data_generation
from src import estimation_au
from src import estimation_jf
from src import estimation_dg
from src import inference_mcmc
from src import results_plots

def setup_logging(log_file="run.log"):
    # Configure logging settings
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        encoding='utf-8'
    )

def load_theta_true(scenario_id):
    # Load true parameter values for a given scenario
    theta_true_path = os.path.join('parameters', f'ThetaTrue{scenario_id}.csv')
    return np.loadtxt(theta_true_path, delimiter=',')

def create_output_directories(scenario_id):
    # Create necessary output directories for a scenario
    base_dir = os.path.join('output', f'scenario_{scenario_id}')
    dirs = ['data', 'mcmc_samples', 'inference', 'plots']
    
    for dir_name in dirs:
        os.makedirs(os.path.join(base_dir, dir_name), exist_ok=True)
    
    return {
        'base': base_dir,
        'data': os.path.join(base_dir, 'data'),
        'mcmc_samples': os.path.join(base_dir, 'mcmc_samples'),
        'inference': os.path.join(base_dir, 'inference'),
        'plots': os.path.join(base_dir, 'plots')
    }

def run_data_generation(theta_true, output_dirs, config):
    # Run data generation step
    logging.info("Starting data generation...")
    
    beta_true = theta_true[:config['p']]
    tausq_true = theta_true[-2]
    sigsq_true = theta_true[-1]
    
    data_generation.run_data_generation(
        output_data_dir=output_dirs['data'],
        m_list=config['m_list'],
        n=config['n'],
        p=config['p'],
        beta_true=beta_true,
        tausq_true=tausq_true,
        sigsq_true=sigsq_true,
        meanX=config['mean_x'],
        varX=config['var_x'],
        K=config['K'],
        num_processes=config['num_processes'],
        global_seed_scenario_offset=config['seed_base']
    )
    
    logging.info("Data generation completed.")

def run_estimation(theta_true, output_dirs, config):
    # Run estimation step for all priors
    estimation_functions = {
        'AU': estimation_au.run_estimation_au,
        'JF': estimation_jf.run_estimation_jf,
        'DG': estimation_dg.run_estimation_dg
    }
    
    base_params = {
        'current_theta_true': theta_true,
        'input_data_dir': output_dirs['data'],
        'output_mcmc_samples_dir': output_dirs['mcmc_samples'],
        'K': config['K'],
        'm_list': config['m_list'],
        'n': config['n'],
        'global_seed_scenario_offset': config['seed_base'],
        'num_processes': config['num_processes']
    }
    
    for prior_name in config['priors']:
        logging.info(f"Starting estimation for prior: {prior_name}")
        
        params = base_params.copy()
        
        if prior_name == 'DG':
            params.update({
                'N': config['dg_N_samples'],
                'warmup': config['dg_warmup'],
                **config['dg_hyperparams']
            })
        else:
            params.update({
                'N': config['default_N_samples'],
                'warmup': config['default_warmup']
            })
        
        try:
            estimation_functions[prior_name](**params)
            logging.info(f"Estimation completed for prior: {prior_name}")
        except Exception as e:
            logging.error(f"Error in estimation for prior {prior_name}: {str(e)}")
            continue

def run_inference(theta_true, output_dirs, config):
    # Run posterior inference step
    logging.info("Starting posterior inference...")
    
    try:
        inference_mcmc.run_inference(
            current_theta_true_inf=theta_true,
            mcmc_samples_input_dir=output_dirs['mcmc_samples'],
            inference_results_output_dir=output_dirs['inference'],
            priors_to_process=config['priors'],
            theta_param_names_list=config['theta_param_names'],
            K_datasets_inf=config['K'],
            m_list_values=config['m_list'],
            n_units=config['n'],
            num_processes=config['num_processes']
        )
        logging.info("Posterior inference completed.")
    except Exception as e:
        logging.error(f"Error in posterior inference: {str(e)}")

def run_visualization(theta_true, output_dirs, config):
    # Run result visualization step
    logging.info("Starting result visualization...")
    
    try:
        results_plots.generate_all_plots(
            current_theta_true_plots=theta_true,
            inference_csv_input_dir=output_dirs['inference'],
            plots_output_dir=output_dirs['plots'],
            m_list_for_plots=config['m_list'],
            theta_standard_names=config['theta_param_names'],
            theta_latex_names_for_plots=config['theta_latex_names'],
            priors_for_plots=config['priors'],
            n_units=config['n']
        )
        logging.info("Result visualization completed.")
    except Exception as e:
        logging.error(f"Error in visualization: {str(e)}")

def create_config():
    # Create configuration dictionary with all simulation parameters
    max_process = mp.cpu_count()
    return {
        # data parameters
        'K': 10000,  # number of simulation datasets
        'm_list': [10, round(10**(3/2)), 100, round(10**(5/2)), 1000],  # number of areas
        'n': 5,  # number of units per area
        'p': 2,  # number of beta coefficients
        'mean_x': [1, 2],
        'var_x': np.array([[4, 1], [1, 1]]),
        
        # MCMC parameters
        'default_N_samples': 2000,
        'default_warmup': 100,
        'dg_N_samples': 20000,
        'dg_warmup': 1000,
        
        # DG specific hyperparameters
        'dg_hyperparams': {
            'a_tau': 5,
            'b_tau': 5,
            'a_sigma': 5,
            'b_sigma': 5
        },
        
        # processing parameters
        'num_processes': max_process // 2,
        'seed_base': 0,
        
        # analysis parameters
        'priors': ['AU', 'JF', 'DG'],
        'theta_param_names': ['beta1', 'beta2', 'tausq', 'sigsq'],
        'theta_latex_names': ['$\\beta_{1}$', '$\\beta_{2}$', '$\\tau^{2}$', '$\\sigma^{2}$']
    }

def run_scenario(scenario_id, config):
    # Run complete simulation pipeline for a single scenario
    logging.info(f"=== Starting scenario {scenario_id} ===")
    
    # setup
    theta_true = load_theta_true(scenario_id)
    output_dirs = create_output_directories(scenario_id)
    config_with_offset = config.copy()
    config_with_offset['seed_base'] += scenario_id
    
    # Pipeline steps
    try:
        run_data_generation(theta_true, output_dirs, config_with_offset)
        run_estimation(theta_true, output_dirs, config_with_offset)
        run_inference(theta_true, output_dirs, config_with_offset)
        run_visualization(theta_true, output_dirs, config_with_offset)
        logging.info(f"=== Scenario {scenario_id} completed ===")
    except Exception as e:
        logging.error(f"Error in scenario {scenario_id}: {str(e)}")
    
    logging.info(f"=== Scenario {scenario_id} completed ===")

def main():
    start_time = time.time()
    
    setup_logging()
    logging.info("Starting simulation pipeline")
    
    config = create_config()
    scenarios = [0, 1]
    
    for scenario_id in scenarios:
        run_scenario(scenario_id, config)
    
    execution_time = time.time() - start_time
    logging.info(f"All simulations completed. Total execution time: {execution_time:.2f} seconds")

if __name__ == "__main__":
    main()