"""
Baseline comparison analysis script.
Loads evaluation results and generates aggregate statistics and comparison plots.
"""

import argparse
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.visualization.plots import PlotGenerator
from src.evaluation.metrics import PricingMetrics


def load_evaluation_results(csv_path: Path) -> pd.DataFrame:
    """Load evaluation results CSV."""
    return pd.read_csv(csv_path)


def compute_aggregate_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute aggregate statistics by different categories.
    
    Returns:
        DataFrame with aggregate statistics
    """
    stats = []
    
    # Overall statistics
    stats.append({
        'category': 'overall',
        'subcategory': 'all',
        'num_points': len(df),
        'mean_relative_error_pct': df['relative_error_pct'].mean(),
        'median_relative_error_pct': df['relative_error_pct'].median(),
        'std_relative_error_pct': df['relative_error_pct'].std(),
        'min_relative_error_pct': df['relative_error_pct'].min(),
        'max_relative_error_pct': df['relative_error_pct'].max(),
        'p95_relative_error_pct': df['relative_error_pct'].quantile(0.95),
        'p99_relative_error_pct': df['relative_error_pct'].quantile(0.99),
        'mean_absolute_error': df['absolute_error'].mean(),
        'rmse': np.sqrt(np.mean(df['absolute_error']**2)),
        'mean_speedup': df['speedup_factor'].mean()
    })
    
    # By moneyness
    if 'moneyness_category' in df.columns:
        for moneyness in ['ITM', 'ATM', 'OTM']:
            subset = df[df['moneyness_category'] == moneyness]
            if len(subset) > 0:
                stats.append({
                    'category': 'by_moneyness',
                    'subcategory': moneyness,
                    'num_points': len(subset),
                    'mean_relative_error_pct': subset['relative_error_pct'].mean(),
                    'median_relative_error_pct': subset['relative_error_pct'].median(),
                    'std_relative_error_pct': subset['relative_error_pct'].std(),
                    'min_relative_error_pct': subset['relative_error_pct'].min(),
                    'max_relative_error_pct': subset['relative_error_pct'].max(),
                    'p95_relative_error_pct': subset['relative_error_pct'].quantile(0.95),
                    'p99_relative_error_pct': subset['relative_error_pct'].quantile(0.99),
                    'mean_absolute_error': subset['absolute_error'].mean(),
                    'rmse': np.sqrt(np.mean(subset['absolute_error']**2)),
                    'mean_speedup': subset['speedup_factor'].mean()
                })
    
    # By time-to-expiry
    if 'time_to_expiry' in df.columns:
        time_bins = [
            ('early', (df['time_to_expiry'].quantile(0.67), df['time_to_expiry'].max())),
            ('mid', (df['time_to_expiry'].quantile(0.33), df['time_to_expiry'].quantile(0.67))),
            ('late', (df['time_to_expiry'].min(), df['time_to_expiry'].quantile(0.33)))
        ]
        
        for bin_name, (t_min, t_max) in time_bins:
            subset = df[(df['time_to_expiry'] >= t_min) & (df['time_to_expiry'] <= t_max)]
            if len(subset) > 0:
                stats.append({
                    'category': 'by_time_to_expiry',
                    'subcategory': bin_name,
                    'num_points': len(subset),
                    'mean_relative_error_pct': subset['relative_error_pct'].mean(),
                    'median_relative_error_pct': subset['relative_error_pct'].median(),
                    'std_relative_error_pct': subset['relative_error_pct'].std(),
                    'min_relative_error_pct': subset['relative_error_pct'].min(),
                    'max_relative_error_pct': subset['relative_error_pct'].max(),
                    'p95_relative_error_pct': subset['relative_error_pct'].quantile(0.95),
                    'p99_relative_error_pct': subset['relative_error_pct'].quantile(0.99),
                    'mean_absolute_error': subset['absolute_error'].mean(),
                    'rmse': np.sqrt(np.mean(subset['absolute_error']**2)),
                    'mean_speedup': subset['speedup_factor'].mean()
                })
    
    return pd.DataFrame(stats)


def generate_comparison_plots(df: pd.DataFrame, output_dir: Path):
    """Generate comparison plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 11
    
    # 1. Predicted vs Actual scatter
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.scatter(df['mc_price'], df['pinn_price'], alpha=0.5, s=20)
    
    # Perfect prediction line
    min_val = min(df['mc_price'].min(), df['pinn_price'].min())
    max_val = max(df['mc_price'].max(), df['pinn_price'].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    ax.set_xlabel('Monte Carlo Price', fontsize=12)
    ax.set_ylabel('PINN Price', fontsize=12)
    ax.set_title('PINN vs Monte Carlo: Predicted vs Actual', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'comparison_predicted_vs_actual.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Error distribution histogram
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Absolute error
    axes[0].hist(df['absolute_error'], bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Absolute Error', fontsize=11)
    axes[0].set_ylabel('Frequency', fontsize=11)
    axes[0].set_title('Absolute Error Distribution', fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].axvline(df['absolute_error'].mean(), color='r', linestyle='--', 
                    label=f'Mean: {df["absolute_error"].mean():.4f}')
    axes[0].legend()
    
    # Relative error
    axes[1].hist(df['relative_error_pct'], bins=50, edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Relative Error (%)', fontsize=11)
    axes[1].set_ylabel('Frequency', fontsize=11)
    axes[1].set_title('Relative Error Distribution', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].axvline(df['relative_error_pct'].mean(), color='r', linestyle='--',
                    label=f'Mean: {df["relative_error_pct"].mean():.2f}%')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'comparison_error_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Error by moneyness
    if 'moneyness_category' in df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        moneyness_order = ['OTM', 'ATM', 'ITM']
        data_to_plot = [df[df['moneyness_category'] == m]['relative_error_pct'].values 
                       for m in moneyness_order if m in df['moneyness_category'].values]
        labels_to_plot = [m for m in moneyness_order if m in df['moneyness_category'].values]
        
        bp = ax.boxplot(data_to_plot, labels=labels_to_plot, patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
            patch.set_alpha(0.7)
        
        ax.set_ylabel('Relative Error (%)', fontsize=11)
        ax.set_xlabel('Moneyness Category', fontsize=11)
        ax.set_title('Error Distribution by Moneyness', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'comparison_error_by_moneyness.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 4. Error by time-to-expiry
    if 'time_to_expiry' in df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Scatter plot
        scatter = ax.scatter(df['time_to_expiry'], df['relative_error_pct'], 
                           alpha=0.5, s=20, c=df['relative_error_pct'], cmap='viridis')
        
        # Moving average
        sorted_idx = np.argsort(df['time_to_expiry'])
        sorted_t = df['time_to_expiry'].values[sorted_idx]
        sorted_err = df['relative_error_pct'].values[sorted_idx]
        
        window = max(50, len(df) // 20)
        moving_avg = pd.Series(sorted_err).rolling(window=window, center=True).mean()
        ax.plot(sorted_t, moving_avg, 'r-', linewidth=2, label='Moving Average')
        
        ax.set_xlabel('Time to Expiry', fontsize=11)
        ax.set_ylabel('Relative Error (%)', fontsize=11)
        ax.set_title('Error vs Time to Expiry', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax, label='Relative Error (%)')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'comparison_error_by_time.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 5. Speedup analysis
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.hist(df['speedup_factor'], bins=50, edgecolor='black', alpha=0.7, color='green')
    ax.set_xlabel('Speedup Factor (MC time / PINN time)', fontsize=11)
    ax.set_ylabel('Frequency', fontsize=11)
    ax.set_title('Computational Speedup Distribution', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.axvline(df['speedup_factor'].mean(), color='r', linestyle='--',
              label=f'Mean: {df["speedup_factor"].mean():.1f}x')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'comparison_speedup_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Comparison plots saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Baseline comparison analysis')
    parser.add_argument('--results-csv', type=str, default='results/evaluation_results.csv',
                       help='Path to evaluation results CSV')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Output directory for comparison results')
    args = parser.parse_args()
    
    print("="*80)
    print("BASELINE COMPARISON ANALYSIS")
    print("="*80)
    
    # Load results
    results_path = Path(args.results_csv)
    if not results_path.exists():
        print(f"ERROR: Results file not found: {results_path}")
        print("Please run comprehensive_evaluate.py first.")
        return
    
    print(f"\n1. Loading evaluation results from {results_path}...")
    df = load_evaluation_results(results_path)
    print(f"  Loaded {len(df)} test points")
    
    # Compute aggregate statistics
    print("\n2. Computing aggregate statistics...")
    stats_df = compute_aggregate_statistics(df)
    
    # Save statistics
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    stats_csv = output_dir / 'baseline_comparison_detailed.csv'
    stats_df.to_csv(stats_csv, index=False)
    print(f"  Detailed statistics saved to: {stats_csv}")
    
    # Print summary
    print("\n3. Summary Statistics:")
    print("\nOverall Performance:")
    overall = stats_df[stats_df['category'] == 'overall'].iloc[0]
    print(f"  Mean relative error: {overall['mean_relative_error_pct']:.2f}%")
    print(f"  Median relative error: {overall['median_relative_error_pct']:.2f}%")
    print(f"  Max relative error: {overall['max_relative_error_pct']:.2f}%")
    print(f"  95th percentile error: {overall['p95_relative_error_pct']:.2f}%")
    print(f"  RMSE: {overall['rmse']:.4f}")
    print(f"  Average speedup: {overall['mean_speedup']:.1f}x")
    
    if 'by_moneyness' in stats_df['category'].values:
        print("\nBy Moneyness:")
        for moneyness in ['ITM', 'ATM', 'OTM']:
            subset = stats_df[(stats_df['category'] == 'by_moneyness') & 
                              (stats_df['subcategory'] == moneyness)]
            if len(subset) > 0:
                row = subset.iloc[0]
                print(f"  {moneyness}: Mean error={row['mean_relative_error_pct']:.2f}%, "
                      f"Max={row['max_relative_error_pct']:.2f}%, N={int(row['num_points'])}")
    
    # Generate plots
    print("\n4. Generating comparison plots...")
    generate_comparison_plots(df, output_dir)
    
    print("\n" + "="*80)
    print("COMPARISON ANALYSIS COMPLETE")
    print("="*80)
    print(f"\nResults saved to: {output_dir}")
    print(f"  - baseline_comparison_detailed.csv: Detailed statistics")
    print(f"  - comparison_*.png: Comparison plots")


if __name__ == '__main__':
    main()

