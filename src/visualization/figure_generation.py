"""
Generate publication-quality figures for results.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
import seaborn as sns

from .plots import PlotGenerator


class FigureGenerator:
    """Generate publication-quality figures."""
    
    def __init__(self, style: str = "paper"):
        """
        Initialize figure generator.
        
        Args:
            style: Figure style ('paper', 'poster', 'presentation')
        """
        self.style = style
        self.set_style(style)
    
    def set_style(self, style: str):
        """Set matplotlib style."""
        if style == "paper":
            plt.rcParams.update({
                'figure.figsize': (6, 4),
                'font.size': 10,
                'axes.labelsize': 10,
                'axes.titlesize': 11,
                'xtick.labelsize': 9,
                'ytick.labelsize': 9,
                'legend.fontsize': 9,
                'figure.titlesize': 12
            })
        elif style == "poster":
            plt.rcParams.update({
                'figure.figsize': (12, 8),
                'font.size': 16,
                'axes.labelsize': 16,
                'axes.titlesize': 18,
                'xtick.labelsize': 14,
                'ytick.labelsize': 14,
                'legend.fontsize': 14,
                'figure.titlesize': 20
            })
        elif style == "presentation":
            plt.rcParams.update({
                'figure.figsize': (10, 6),
                'font.size': 14,
                'axes.labelsize': 14,
                'axes.titlesize': 16,
                'xtick.labelsize': 12,
                'ytick.labelsize': 12,
                'legend.fontsize': 12,
                'figure.titlesize': 18
            })
    
    def generate_main_results_figure(
        self,
        predicted_prices: np.ndarray,
        benchmark_prices: np.ndarray,
        dimensions: np.ndarray,
        times_pinn: np.ndarray,
        times_mc: np.ndarray,
        save_path: Path,
        show: bool = False
    ):
        """
        Generate main results figure with multiple subplots.
        
        Args:
            predicted_prices: PINN predicted prices
            benchmark_prices: Benchmark (Monte Carlo) prices
            dimensions: Array of dimensions tested
            times_pinn: Computation times for PINN
            times_mc: Computation times for Monte Carlo
            save_path: Path to save figure
            show: Whether to display plot
        """
        fig = plt.figure(figsize=(14, 10))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        # Subplot 1: Predicted vs Actual
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.scatter(benchmark_prices, predicted_prices, alpha=0.6, s=50)
        min_val = min(np.min(benchmark_prices), np.min(predicted_prices))
        max_val = max(np.max(benchmark_prices), np.max(predicted_prices))
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        ax1.set_xlabel('Monte Carlo Price')
        ax1.set_ylabel('PINN Predicted Price')
        ax1.set_title('(a) Pricing Accuracy')
        ax1.grid(True, alpha=0.3)
        
        # Subplot 2: Error distribution
        ax2 = fig.add_subplot(gs[0, 1])
        errors = predicted_prices - benchmark_prices
        ax2.hist(errors, bins=50, alpha=0.7, edgecolor='black')
        ax2.axvline(x=0, color='r', linestyle='--', linewidth=2)
        ax2.set_xlabel('Prediction Error')
        ax2.set_ylabel('Frequency')
        ax2.set_title('(b) Error Distribution')
        ax2.grid(True, alpha=0.3)
        
        # Subplot 3: Computational scaling (linear)
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.plot(dimensions, times_pinn, 'o-', linewidth=2, label='PINN', markersize=8)
        ax3.plot(dimensions, times_mc, 's-', linewidth=2, label='Monte Carlo', markersize=8)
        ax3.set_xlabel('Number of Assets (N)')
        ax3.set_ylabel('Computation Time (seconds)')
        ax3.set_title('(c) Computational Scaling')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Subplot 4: Computational scaling (log-log)
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.loglog(dimensions, times_pinn, 'o-', linewidth=2, label='PINN', markersize=8)
        ax4.loglog(dimensions, times_mc, 's-', linewidth=2, label='Monte Carlo', markersize=8)
        ax4.set_xlabel('Number of Assets (N)')
        ax4.set_ylabel('Computation Time (seconds)')
        ax4.set_title('(d) Computational Scaling (Log-Log)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # Subplot 5: Relative error by dimension
        ax5 = fig.add_subplot(gs[2, :])
        relative_errors = np.abs(errors / (benchmark_prices + 1e-8))
        ax5.plot(dimensions, relative_errors, 'o-', linewidth=2, markersize=8)
        ax5.set_xlabel('Number of Assets (N)')
        ax5.set_ylabel('Mean Relative Error')
        ax5.set_title('(e) Pricing Error vs Dimension')
        ax5.grid(True, alpha=0.3)
        ax5.set_yscale('log')
        
        plt.suptitle('PINN vs Monte Carlo: High-Dimensional Option Pricing', fontsize=14, fontweight='bold')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def generate_convergence_figure(
        self,
        history: Dict[str, List[float]],
        save_path: Path,
        show: bool = False
    ):
        """
        Generate training convergence figure.
        
        Args:
            history: Training history
            save_path: Path to save figure
            show: Whether to display plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        epochs = history['epoch']
        
        axes[0].semilogy(epochs, history['total_loss'], linewidth=2, color='blue')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Total Loss (log scale)')
        axes[0].set_title('(a) Total Loss')
        axes[0].grid(True, alpha=0.3)
        
        axes[1].semilogy(epochs, history['pde_loss'], linewidth=2, label='PDE Loss', color='green')
        axes[1].semilogy(epochs, history['bc_loss'], linewidth=2, label='BC Loss', color='orange')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss (log scale)')
        axes[1].set_title('(b) Component Losses')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def save_figure(
        self,
        fig,
        save_path: Path,
        formats: List[str] = ['pdf', 'png'],
        dpi: int = 300
    ):
        """
        Save figure in multiple formats.
        
        Args:
            fig: Matplotlib figure object
            save_path: Base path for saving
            formats: List of formats ('pdf', 'png', 'svg')
            dpi: Resolution for raster formats
        """
        base_path = Path(save_path)
        base_name = base_path.stem
        
        for fmt in formats:
            if fmt == 'pdf':
                fig.savefig(base_path.parent / f"{base_name}.pdf", format='pdf', bbox_inches='tight')
            elif fmt == 'png':
                fig.savefig(base_path.parent / f"{base_name}.png", format='png', dpi=dpi, bbox_inches='tight')
            elif fmt == 'svg':
                fig.savefig(base_path.parent / f"{base_name}.svg", format='svg', bbox_inches='tight')




