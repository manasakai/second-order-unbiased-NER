# Preliminaries ==================================================

# Import libraries
import os
import logging
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from svglib.svglib import svg2rlg
from reportlab.graphics import renderPDF

def create_plot(plot_type, bias, MSE, coverage, m_list, theta_names_list, prior_list, prior_colors):
    """Create a plot for the specified type (Bias, MSE, or CoverageProbability)"""
    
    # Plot settings
    xaxis_title_text = '$\\log_{10}(m)$'

    if plot_type == 'Bias':
        yaxis_title_text = '$|E(\\hat{\\theta}_{r}-\\theta_{r})|$'
        title_standoff = 0
        margin = dict(l=70, r=10, t=40, b=10)
    elif plot_type == 'MSE':
        yaxis_title_text = '$\\log_{10} E[(\\hat{\\theta}_{r}-\\theta_{r})^2]$'
        title_standoff = 0
        margin = dict(l=60, r=10, t=40, b=10)
    elif plot_type == 'CoverageProbability':
        yaxis_title_text = 'Coverage probability'
        title_standoff = 10
        margin = dict(l=60, r=10, t=40, b=10)

    # Make subplots
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=theta_names_list,
        shared_xaxes=False,
        shared_yaxes=False,
        horizontal_spacing=0.13,
        vertical_spacing=0.18
    )

    # Create indices for parameters and priors
    theta_indices = {f'param_{i}': i for i in range(len(theta_names_list))}
    prior_indices = {prior: i for i, prior in enumerate(prior_list)}

    # Add traces for each parameter and prior
    for theta_index in range(len(theta_names_list)):
        row = (theta_index // 2) + 1  # Calculate row index (1-based)
        col = (theta_index % 2) + 1   # Calculate column index (1-based)

        for prior_index, prior in enumerate(prior_list):
            # Select y-values based on plot type
            if plot_type == 'Bias':
                y = np.abs(bias[:, prior_index, theta_index])
            elif plot_type == 'MSE':
                y = np.log10(MSE[:, prior_index, theta_index])
            elif plot_type == 'CoverageProbability':
                y = coverage[:, prior_index, theta_index]

            # Add trace
            fig.add_trace(
                go.Scatter(
                    x=np.log10(m_list),
                    y=y,
                    name=prior if theta_index == 0 else None,
                    mode='lines+markers',
                    opacity=1,
                    line=dict(
                        color=prior_colors[prior],
                        width=1
                    ),
                    marker=dict(size=5),
                    showlegend=(theta_index == 0)
                ),
                row=row,
                col=col
            )

            # Add baseline for coverage probability
            if plot_type == 'CoverageProbability':
                fig.add_shape(
                    type='line',
                    x0=1,
                    x1=3,
                    y0=0.95,
                    y1=0.95,
                    opacity=1,
                    line=dict(
                        color='black',
                        dash='dash',
                        width=1
                    ),
                    row=row,
                    col=col
                )

        # Update axes
        fig.update_xaxes(title_text=xaxis_title_text)
        fig.update_yaxes(
            title_text=yaxis_title_text,
            title_standoff=title_standoff
        )

    # Adjust subplot title positions
    for annotation in fig['layout']['annotations']:
        annotation['yanchor'] = 'bottom'
        annotation['y'] -= 0.02

    # Update layout
    fig.update_layout(
        font=dict(family='Times New Roman'),
        margin=margin,
        legend=dict(
            title_text='Prior',
            x=1.02,
            y=1,
            traceorder='normal',
            bgcolor='white',
            bordercolor='black',
            borderwidth=1
        ),
        height=500,
        width=800
    )

    return fig

def save_plot(fig, plot_type, output_dir):
    """Save the figure as PDF"""
    fname = plot_type + '_summary'

    # Save as SVG first
    svg_path = os.path.join(output_dir, fname + '.svg')
    pdf_path = os.path.join(output_dir, fname + '.pdf')
    
    fig.write_image(svg_path)

    # Convert SVG to PDF
    renderPDF.drawToFile(svg2rlg(svg_path), pdf_path)

    # Remove the SVG file
    os.remove(svg_path)

    logging.info(f"  Results Plots: Saved {plot_type} plot to {pdf_path}")

def generate_all_plots(
    current_theta_true_plots,
    inference_csv_input_dir,
    plots_output_dir,
    m_list_for_plots,
    theta_standard_names,
    theta_latex_names_for_plots,
    priors_for_plots,
    n_units
):
    """
    Generate all plots (Bias, MSE, CoverageProbability) and save them as PDFs
    
    Parameters:
    - current_theta_true_plots: array of true parameter values
    - inference_csv_input_dir: directory containing inference CSV files
    - plots_output_dir: directory to save plot PDFs
    - m_list_for_plots: list of m values
    - theta_standard_names: list of parameter names for file reading
    - theta_latex_names_for_plots: list of LaTeX parameter names for plot labels
    - priors_for_plots: list of prior names
    - n_units: number of units per area
    """
    
    logging.info("  Results Plots: Starting plot generation...")
    
    # Define color mapping
    prior_colors = {
        'AU': 'dodgerblue',
        'JF': 'tomato',
        'DG': 'mediumseagreen'
    }
    
    # Initialize arrays to store results
    bias = np.zeros((len(m_list_for_plots), len(priors_for_plots), len(theta_standard_names)))
    MSE = np.zeros((len(m_list_for_plots), len(priors_for_plots), len(theta_standard_names)))
    coverage = np.zeros((len(m_list_for_plots), len(priors_for_plots), len(theta_standard_names)))

    # Load data for each prior
    for prior_index, prior in enumerate(priors_for_plots):
        bias_file = os.path.join(inference_csv_input_dir, f'bias_{prior}.csv')
        MSE_file = os.path.join(inference_csv_input_dir, f'MSE_{prior}.csv')
        coverage_file = os.path.join(inference_csv_input_dir, f'CoverageProbability_{prior}.csv')
        
        if os.path.exists(bias_file):
            bias_prior = np.loadtxt(bias_file, delimiter=',')
            bias[:, prior_index, :] = bias_prior
        else:
            logging.info(f"  Results Plots: Warning - {bias_file} not found")
            
        if os.path.exists(MSE_file):
            MSE_prior = np.loadtxt(MSE_file, delimiter=',')
            MSE[:, prior_index, :] = MSE_prior
        else:
            logging.info(f"  Results Plots: Warning - {MSE_file} not found")
            
        if os.path.exists(coverage_file):
            coverage_prior = np.loadtxt(coverage_file, delimiter=',')
            coverage[:, prior_index, :] = coverage_prior
        else:
            logging.info(f"  Results Plots: Warning - {coverage_file} not found")

    # List of plots to generate
    plot_list = ['Bias', 'MSE', 'CoverageProbability']

    # Generate each plot
    for plot_type in plot_list:
        logging.info(f"  Results Plots: Creating {plot_type} plot...")

        # Create plot
        fig = create_plot(
            plot_type, bias, MSE, coverage, 
            m_list_for_plots, theta_latex_names_for_plots, 
            priors_for_plots, prior_colors
        )

        # Save plot
        save_plot(fig, plot_type, plots_output_dir)

    logging.info("  Results Plots: Plot generation completed!")

# For backward compatibility (if someone tries to run this file directly)
if __name__ == '__main__':
    logging.info("This module is designed to be imported and used from run.py")
    logging.info("Please run run.py instead.")