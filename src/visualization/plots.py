"""
Plotting functions for option pricing results.
"""

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import seaborn as sns
from typing import Optional, List, Dict
from pathlib import Path


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12


class PlotGenerator:
    """Generate plots for option pricing results."""
    
    @staticmethod
    def plot_convergence(
        history: Dict[str, List[float]],
        save_path: Optional[Path] = None,
        show: bool = True
    ):
        """
        Plot training convergence (loss vs epoch) with enhanced metrics.
        
        Args:
            history: Training history dictionary with 'epoch', 'total_loss', 'pde_loss', 'bc_loss',
                     and optionally 'gradient_norm', 'learning_rate', 'lambda_pde', 'lambda_bc'
            save_path: Path to save figure
            show: Whether to display plot
        """
        epochs = history['epoch']
        
        # Determine number of subplots based on available metrics
        has_grad_norm = 'gradient_norm' in history and len(history['gradient_norm']) > 0
        has_lr = 'learning_rate' in history and len(history['learning_rate']) > 0
        has_weights = 'lambda_pde' in history and len(history['lambda_pde']) > 0
        
        # Create subplots: 2x2 or 2x3 depending on available metrics
        if has_grad_norm or has_lr or has_weights:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            axes = axes.flatten()
        else:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        plot_idx = 0
        
        # Total loss
        axes[plot_idx].semilogy(epochs, history['total_loss'], label='Total Loss', linewidth=2, color='black')
        axes[plot_idx].set_xlabel('Epoch')
        axes[plot_idx].set_ylabel('Loss (log scale)')
        axes[plot_idx].set_title('Total Loss Convergence')
        axes[plot_idx].legend()
        axes[plot_idx].grid(True, alpha=0.3)
        plot_idx += 1
        
        # Component losses
        axes[plot_idx].semilogy(epochs, history['pde_loss'], label='PDE Loss', linewidth=2, color='blue')
        axes[plot_idx].semilogy(epochs, history['bc_loss'], label='BC Loss', linewidth=2, color='red')
        axes[plot_idx].set_xlabel('Epoch')
        axes[plot_idx].set_ylabel('Loss (log scale)')
        axes[plot_idx].set_title('Component Losses')
        axes[plot_idx].legend()
        axes[plot_idx].grid(True, alpha=0.3)
        plot_idx += 1
        
        # Gradient norm
        if has_grad_norm:
            axes[plot_idx].semilogy(epochs, history['gradient_norm'], label='Gradient Norm', linewidth=2, color='green')
            axes[plot_idx].set_xlabel('Epoch')
            axes[plot_idx].set_ylabel('Gradient Norm (log scale)')
            axes[plot_idx].set_title('Gradient Norm')
            axes[plot_idx].legend()
            axes[plot_idx].grid(True, alpha=0.3)
            plot_idx += 1
        
        # Learning rate
        if has_lr:
            axes[plot_idx].semilogy(epochs, history['learning_rate'], label='Learning Rate', linewidth=2, color='purple')
            axes[plot_idx].set_xlabel('Epoch')
            axes[plot_idx].set_ylabel('Learning Rate (log scale)')
            axes[plot_idx].set_title('Learning Rate Schedule')
            axes[plot_idx].legend()
            axes[plot_idx].grid(True, alpha=0.3)
            plot_idx += 1
        
        # Loss weights (if adaptive)
        if has_weights:
            if plot_idx < len(axes):
                axes[plot_idx].plot(epochs, history['lambda_pde'], label='λ_pde', linewidth=2, color='blue')
                axes[plot_idx].plot(epochs, history['lambda_bc'], label='λ_bc', linewidth=2, color='red')
                axes[plot_idx].set_xlabel('Epoch')
                axes[plot_idx].set_ylabel('Loss Weight')
                axes[plot_idx].set_title('Adaptive Loss Weights')
                axes[plot_idx].legend()
                axes[plot_idx].grid(True, alpha=0.3)
                axes[plot_idx].set_yscale('log')
                plot_idx += 1
        
        # Hide unused subplots
        for idx in range(plot_idx, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    @staticmethod
    def plot_price_surface_2d(
        S: np.ndarray,
        t: np.ndarray,
        prices: np.ndarray,
        save_path: Optional[Path] = None,
        show: bool = True
    ):
        """
        Plot 2D price surface (for single asset option).
        
        Args:
            S: Asset prices (N,)
            t: Time values (M,)
            prices: Option prices (N, M)
            save_path: Path to save figure
            show: Whether to display plot
        """
        T_mesh, S_mesh = np.meshgrid(t, S)
        
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        surf = ax.plot_surface(S_mesh, T_mesh, prices, cmap='viridis', alpha=0.8)
        ax.set_xlabel('Asset Price S')
        ax.set_ylabel('Time to Expiry τ')
        ax.set_zlabel('Option Price V')
        ax.set_title('Option Price Surface')
        
        fig.colorbar(surf, ax=ax, shrink=0.5)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    @staticmethod
    def plot_error_distribution(
        errors: np.ndarray,
        error_type: str = "absolute",
        save_path: Optional[Path] = None,
        show: bool = True
    ):
        """
        Plot error distribution histogram.
        
        Args:
            errors: Array of errors
            error_type: Type of error ("absolute" or "relative")
            save_path: Path to save figure
            show: Whether to display plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        axes[0].hist(errors, bins=50, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel(f'{error_type.capitalize()} Error', fontsize=11)
        axes[0].set_ylabel('Frequency', fontsize=11)
        axes[0].set_title(f'{error_type.capitalize()} Error Distribution', fontsize=12, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].axvline(np.mean(errors), color='r', linestyle='--',
                       label=f'Mean: {np.mean(errors):.4f}')
        axes[0].legend()
        
        # Cumulative distribution
        sorted_errors = np.sort(errors)
        cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
        axes[1].plot(sorted_errors, cumulative, linewidth=2)
        axes[1].set_xlabel(f'{error_type.capitalize()} Error', fontsize=11)
        axes[1].set_ylabel('Cumulative Probability', fontsize=11)
        axes[1].set_title(f'{error_type.capitalize()} Error CDF', fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    @staticmethod
    def plot_error_by_moneyness(
        errors: np.ndarray,
        moneyness_categories: np.ndarray,
        save_path: Optional[Path] = None,
        show: bool = True
    ):
        """
        Plot error distribution by moneyness category.
        
        Args:
            errors: Array of errors
            moneyness_categories: Array of moneyness categories (ITM, ATM, OTM)
            save_path: Path to save figure
            show: Whether to display plot
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        moneyness_order = ['OTM', 'ATM', 'ITM']
        data_to_plot = [errors[moneyness_categories == m] for m in moneyness_order 
                       if m in moneyness_categories]
        labels_to_plot = [m for m in moneyness_order if m in moneyness_categories]
        
        bp = ax.boxplot(data_to_plot, labels=labels_to_plot, patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
            patch.set_alpha(0.7)
        
        ax.set_ylabel('Error', fontsize=11)
        ax.set_xlabel('Moneyness Category', fontsize=11)
        ax.set_title('Error Distribution by Moneyness', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    @staticmethod
    def plot_error_by_time(
        errors: np.ndarray,
        time_to_expiry: np.ndarray,
        save_path: Optional[Path] = None,
        show: bool = True
    ):
        """
        Plot error vs time to expiry.
        
        Args:
            errors: Array of errors
            time_to_expiry: Array of time to expiry values
            save_path: Path to save figure
            show: Whether to display plot
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Scatter plot
        scatter = ax.scatter(time_to_expiry, errors, alpha=0.5, s=20, 
                            c=errors, cmap='viridis')
        
        # Moving average
        sorted_idx = np.argsort(time_to_expiry)
        sorted_t = time_to_expiry[sorted_idx]
        sorted_err = errors[sorted_idx]
        
        window = max(50, len(errors) // 20)
        moving_avg = pd.Series(sorted_err).rolling(window=window, center=True).mean()
        ax.plot(sorted_t, moving_avg, 'r-', linewidth=2, label='Moving Average')
        
        ax.set_xlabel('Time to Expiry', fontsize=11)
        ax.set_ylabel('Error', fontsize=11)
        ax.set_title('Error vs Time to Expiry', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax, label='Error')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    @staticmethod
    def plot_speedup_analysis(
        speedup_factors: np.ndarray,
        save_path: Optional[Path] = None,
        show: bool = True
    ):
        """
        Plot computational speedup distribution.
        
        Args:
            speedup_factors: Array of speedup factors
            save_path: Path to save figure
            show: Whether to display plot
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.hist(speedup_factors, bins=50, edgecolor='black', alpha=0.7, color='green')
        ax.set_xlabel('Speedup Factor (MC time / PINN time)', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title('Computational Speedup Distribution', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.axvline(np.mean(speedup_factors), color='r', linestyle='--',
                  label=f'Mean: {np.mean(speedup_factors):.1f}x')
        ax.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    @staticmethod
    def plot_predicted_vs_actual(
        predicted: np.ndarray,
        actual: np.ndarray,
        method_name: str = "PINN",
        save_path: Optional[Path] = None,
        show: bool = True
    ):
        """
        Plot predicted vs actual prices.
        
        Args:
            predicted: Predicted prices
            actual: Actual/benchmark prices
            method_name: Name of the method
            save_path: Path to save figure
            show: Whether to display plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Scatter plot
        axes[0].scatter(actual, predicted, alpha=0.5, s=50)
        min_val = min(np.min(actual), np.min(predicted))
        max_val = max(np.max(actual), np.max(predicted))
        axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect prediction')
        axes[0].set_xlabel('Actual Price')
        axes[0].set_ylabel('Predicted Price')
        axes[0].set_title(f'{method_name}: Predicted vs Actual')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Error distribution
        errors = predicted - actual
        axes[1].hist(errors, bins=50, alpha=0.7, edgecolor='black')
        axes[1].axvline(x=0, color='r', linestyle='--', linewidth=2, label='Zero error')
        axes[1].set_xlabel('Prediction Error')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Error Distribution')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    @staticmethod
    def plot_scaling_analysis(
        dimensions: np.ndarray,
        times: Dict[str, np.ndarray],
        save_path: Optional[Path] = None,
        show: bool = True
    ):
        """
        Plot computational time scaling with dimension.
        
        Args:
            dimensions: Array of dimensions (number of assets)
            times: Dictionary mapping method names to computation time arrays
            save_path: Path to save figure
            show: Whether to display plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Linear scale
        for method_name, time_array in times.items():
            axes[0].plot(dimensions, time_array, marker='o', linewidth=2, label=method_name, markersize=8)
        axes[0].set_xlabel('Number of Assets (N)')
        axes[0].set_ylabel('Computation Time (seconds)')
        axes[0].set_title('Computational Time Scaling')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Log-log scale
        for method_name, time_array in times.items():
            axes[1].loglog(dimensions, time_array, marker='o', linewidth=2, label=method_name, markersize=8)
        axes[1].set_xlabel('Number of Assets (N)')
        axes[1].set_ylabel('Computation Time (seconds)')
        axes[1].set_title('Computational Time Scaling (Log-Log)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    @staticmethod
    def plot_greeks(
        S: np.ndarray,
        greeks: Dict[str, np.ndarray],
        asset_idx: int = 0,
        save_path: Optional[Path] = None,
        show: bool = True
    ):
        """
        Plot option Greeks.
        
        Args:
            S: Asset prices
            greeks: Dictionary mapping Greek names to values
            asset_idx: Asset index (for multi-asset options)
            save_path: Path to save figure
            show: Whether to display plot
        """
        num_greeks = len(greeks)
        if num_greeks == 0:
            return
        
        cols = min(3, num_greeks)
        rows = (num_greeks + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
        if num_greeks == 1:
            axes = [axes]
        else:
            axes = axes.flatten() if rows > 1 else axes
        
        for idx, (greek_name, greek_values) in enumerate(greeks.items()):
            ax = axes[idx]
            if greek_values.ndim > 1:
                # Multi-asset: plot for specific asset
                values = greek_values[:, asset_idx]
            else:
                values = greek_values
            
            ax.plot(S, values, linewidth=2)
            ax.set_xlabel('Asset Price')
            ax.set_ylabel(greek_name.capitalize())
            ax.set_title(f'{greek_name.capitalize()} vs Asset Price')
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(num_greeks, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
    
    @staticmethod
    def plot_comparison_table(
        results_df,
        save_path: Optional[Path] = None,
        show: bool = True
    ):
        """
        Plot comparison table of methods.
        
        Args:
            results_df: DataFrame with comparison results
            save_path: Path to save figure
            show: Whether to display plot
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.axis('tight')
        ax.axis('off')
        
        table = ax.table(
            cellText=results_df.values,
            colLabels=results_df.columns,
            cellLoc='center',
            loc='center',
            bbox=[0, 0, 1, 1]
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        
        # Style header
        for i in range(len(results_df.columns)):
            table[(0, i)].set_facecolor('#40466e')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        plt.title('Method Comparison', fontsize=14, fontweight='bold', pad=20)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        if show:
            plt.show()
        else:
            plt.close()
