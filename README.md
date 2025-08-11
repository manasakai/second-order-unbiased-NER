# second-order-unbiased-NER

This repository provides the source code for reproducing the simulation studies on the nested error regression (NER) model, as presented in the paper **"Priors for second-order unbiased Bayes estimators"**. The code allows you to generate data, estimate Bayes estimators using different priors, and create summary plots for performance metrics such as bias, MSE, and coverage probability.

**Paper reference**:  Mana Sakai, Takeru Matsuda, and Tatsuya Kubokawa. (2024). Priors for second-order unbiased Bayes estimators. [arXiv:2412.19187](https://arxiv.org/abs/2412.19187).

## Notes on arXiv Versions

The current `main` branch corresponds to the code used for the latest version of our paper.
For reproducibility, the code corresponding to **version 1** is preserved in the [`arxiv-v1`](https://github.com/manasakai/second-order-unbiased-NER/tree/arxiv-v1) branch. However, we recommend **not** using this version, because the initial seeding protocol in our simulation studies was flawed: child processes in the multiprocessing setup were not seeded independently, causing seed duplication. To reproduce the revised results, please use the code in the `main` branch.

## Repository Structure

```
.
├── parameters/
│   ├── ThetaTrue0.csv    # Parameter scenario 0: β₁=β₂=τ²=σ²=1
│   └── ThetaTrue1.csv    # Parameter scenario 1: β₁=β₂=1, τ²=0.5, σ²=4
├── src/
│   ├── data_generation.py     # Data generation module
│   ├── estimation_au.py       # Estimation with [AU] prior
│   ├── estimation_jf.py       # Estimation with [JF] prior
│   ├── estimation_dg.py       # Estimation with [DG] prior
│   ├── inference_mcmc.py      # MCMC convergence and posterior inference
│   ├── mcmc_convergence.py    # MCMC diagnostic tools
│   └── results_plots.py       # Result visualization
├── requirements.txt           # Python dependencies
└── run.py                    # Main execution script
```

## Implementation

Simply run the main script to execute the complete simulation pipeline:

```bash
python run.py
```

This will automatically:
1. Generate simulation data for both parameter scenarios
2. Estimate Bayes estimators using all three priors
3. Perform posterior inference and convergence diagnostics
4. Generate summary plots

## Configuration

The simulation parameters can be modified in the `create_config()` function in `run.py`:

- **K**: Number of simulation datasets (default: 10000)
- **m_list**: Number of areas for each scenario (default: [10, 32, 100, 316, 1000])
- **n**: Number of units per area (default: 5)
- **p**: Number of regression coefficients (default: 2)
- **N_samples**: MCMC chain length (default: 2000 for AU/JF, 20000 for DG)
- **num_processes**: Number of parallel processes (default: half of available CPU cores)

## Parameter Scenarios

The repository includes two predefined parameter scenarios:

- **Scenario 0** (`ThetaTrue0.csv`): $\beta_{1}=\beta_{2}=\tau^{2}=\sigma^{2}=1$
- **Scenario 1** (`ThetaTrue1.csv`): $\beta_{1}=\beta_{2}=1,\tau^{2}=0.5,\sigma^{2}=4$

## Outputs

Results are organized by scenario in the `output/` directory:

```
output/
├── scenario_0/
│   ├── data/              # Generated simulation datasets
│   ├── mcmc_samples/      # MCMC posterior samples
│   ├── inference/         # Posterior statistics (CSV files)
│   └── plots/             # Summary plots (PDF files)
└── scenario_1/
    └── ...                # Same structure for scenario_0
```

### Generated Files

- **Data**: `data_m={m}.npy` - Simulation datasets for each m value
- **MCMC Samples**: `MCMCsample_{prior}.npy` - Posterior samples for each prior
- **Inference Results**:
  - `mean_{prior}.csv` - Posterior mean estimates
  - `bias_{prior}.csv` - Bias estimates
  - `MSE_{prior}.csv` - Mean squared error
  - `CoverageProbability_{prior}.csv` - Coverage probabilities
- **Plots**:
  - `Bias_summary.pdf` - Absolute bias comparison across priors
  - `MSE_summary.pdf` - MSE comparison across priors
  - `CoverageProbability_summary.pdf` - Coverage probability comparison across priors

## Prior Specifications

The code implements three different prior specifications (refer to the paper for definitions of these priors):

- **[AU]**: The asymptotically unbiased prior
- **[JF]**: Jeffreys’ prior for the variance components
- **[DG]**: The hierarchical prior proposed by Datta and Ghosh (1991)

Refer to the paper for detailed mathematical definitions of these priors.

## Requirements

- **Python versions**: Tested on Python 3.12.3 (Windows 11) and Python 3.13.0 (macOS 15 Sequoia).
- **Required libraries**: Check the requirements.txt file for the list of dependencies.


## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
