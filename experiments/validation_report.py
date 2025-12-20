"""
Comprehensive validation report comparing PINN with multiple baselines.
Generates detailed analysis and visualizations.
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.visualization.plots import PlotGenerator


def load_evaluation_results(results_dir: Path) -> pd.DataFrame:
    """Load evaluation results CSV."""
    results_file = results_dir / 'evaluation_results.csv'
    if not results_file.exists():
        raise FileNotFoundError(f"Evaluation results not found: {results_file}")
    return pd.read_csv(results_file)


def load_baseline_comparison(results_dir: Path) -> pd.DataFrame:
    """Load baseline comparison CSV."""
    comparison_file = results_dir / 'baseline_comparison.csv'
    if not comparison_file.exists():
        raise FileNotFoundError(f"Baseline comparison not found: {comparison_file}")
    return pd.read_csv(comparison_file)


def load_performance_summary(results_dir: Path) -> pd.DataFrame:
    """Load performance summary CSV."""
    summary_file = results_dir / 'performance_summary.csv'
    if not summary_file.exists():
        raise FileNotFoundError(f"Performance summary not found: {summary_file}")
    return pd.read_csv(summary_file)


def generate_validation_report(results_dir: Path, output_dir: Path):
    """Generate comprehensive validation report."""
    print("="*80)
    print("GENERATING VALIDATION REPORT")
    print("="*80)
    
    # Load data
    print("\n1. Loading evaluation data...")
    try:
        df_results = load_evaluation_results(results_dir)
        df_comparison = load_baseline_comparison(results_dir)
        df_performance = load_performance_summary(results_dir)
        print(f"  ✓ Loaded {len(df_results)} evaluation results")
        print(f"  ✓ Loaded {len(df_comparison)} comparison metrics")
        print(f"  ✓ Loaded {len(df_performance)} performance metrics")
    except FileNotFoundError as e:
        print(f"  ERROR: {e}")
        return
    
    # Filter valid results
    valid_mask = (
        df_results['pinn_price'].notna() & 
        df_results['mc_price'].notna() &
        (df_results['mc_price'] > 0) &
        np.isfinite(df_results['relative_error_pct'])
    )
    df_valid = df_results[valid_mask].copy()
    
    print(f"\n2. Valid results: {len(df_valid)}/{len(df_results)}")
    
    # Overall statistics
    print("\n3. Overall Performance Statistics:")
    print("-" * 80)
    
    overall = df_comparison[df_comparison['category'] == 'overall']
    for _, row in overall.iterrows():
        metric = row['metric_name']
        pinn_val = row['pinn_value']
        mc_val = row['mc_value']
        diff = row['difference']
        print(f"  {metric}:")
        print(f"    PINN: {pinn_val:.6f}")
        print(f"    MC:   {mc_val:.6f}")
        print(f"    Diff: {diff:.6f} ({row['relative_difference_pct']:.2f}%)")
    
    # Performance by moneyness
    print("\n4. Performance by Moneyness:")
    print("-" * 80)
    for moneyness in ['ITM', 'ATM', 'OTM']:
        subset = df_comparison[df_comparison['category'] == f'by_moneyness_{moneyness}']
        if len(subset) > 0:
            mean_err = subset[subset['metric_name'] == 'mean_relative_error_pct']
            if len(mean_err) > 0:
                print(f"  {moneyness}:")
                print(f"    Mean relative error: {mean_err.iloc[0]['pinn_value']:.2f}%")
    
    # Performance by time-to-expiry
    print("\n5. Performance by Time-to-Expiry:")
    print("-" * 80)
    for time_bin in ['early', 'mid', 'late']:
        subset = df_comparison[df_comparison['category'] == f'by_time_{time_bin}']
        if len(subset) > 0:
            mean_err = subset[subset['metric_name'] == 'mean_relative_error_pct']
            if len(mean_err) > 0:
                print(f"  {time_bin}:")
                print(f"    Mean relative error: {mean_err.iloc[0]['pinn_value']:.2f}%")
    
    # Error distribution analysis
    print("\n6. Error Distribution Analysis:")
    print("-" * 80)
    rel_errors = df_valid['relative_error_pct'].values
    print(f"  Mean: {np.mean(rel_errors):.2f}%")
    print(f"  Median: {np.median(rel_errors):.2f}%")
    print(f"  Std: {np.std(rel_errors):.2f}%")
    print(f"  Min: {np.min(rel_errors):.2f}%")
    print(f"  Max: {np.max(rel_errors):.2f}%")
    print(f"  95th percentile: {np.percentile(rel_errors, 95):.2f}%")
    print(f"  99th percentile: {np.percentile(rel_errors, 99):.2f}%")
    
    # Computational performance
    print("\n7. Computational Performance:")
    print("-" * 80)
    speedup = df_performance[df_performance['metric'] == 'avg_speedup']
    if len(speedup) > 0:
        print(f"  Average speedup: {speedup.iloc[0]['value']:.1f}x")
    
    pinn_time = df_performance[df_performance['metric'] == 'pinn_avg_time_ms']
    mc_time = df_performance[df_performance['metric'] == 'mc_avg_time_ms']
    if len(pinn_time) > 0 and len(mc_time) > 0:
        print(f"  PINN time: {pinn_time.iloc[0]['value']:.2f} ms/point")
        print(f"  MC time: {mc_time.iloc[0]['value']:.2f} ms/point")
    
    # Generate visualizations
    print("\n8. Generating visualizations...")
    figures_dir = output_dir / 'figures'
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # Error distribution
    PlotGenerator.plot_error_distribution(
        rel_errors,
        error_type='relative',
        save_path=figures_dir / 'error_distribution.png',
        show=False
    )
    print("  ✓ Error distribution plot saved")
    
    # Error by moneyness
    if 'moneyness_category' in df_valid.columns:
        PlotGenerator.plot_error_by_moneyness(
            rel_errors,
            df_valid['moneyness_category'].values,
            save_path=figures_dir / 'error_by_moneyness.png',
            show=False
        )
        print("  ✓ Error by moneyness plot saved")
    
    # Error by time
    if 'time_to_expiry' in df_valid.columns:
        PlotGenerator.plot_error_by_time(
            rel_errors,
            df_valid['time_to_expiry'].values,
            save_path=figures_dir / 'error_by_time.png',
            show=False
        )
        print("  ✓ Error by time plot saved")
    
    # Predicted vs Actual
    PlotGenerator.plot_predicted_vs_actual(
        df_valid['pinn_price'].values,
        df_valid['mc_price'].values,
        method_name="PINN vs MC",
        save_path=figures_dir / 'predicted_vs_actual.png',
        show=False
    )
    print("  ✓ Predicted vs actual plot saved")
    
    # Save detailed report
    report_file = output_dir / 'validation_report.txt'
    with open(report_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("PINN MODEL VALIDATION REPORT\n")
        f.write("="*80 + "\n\n")
        
        f.write("1. OVERALL PERFORMANCE\n")
        f.write("-" * 80 + "\n")
        for _, row in overall.iterrows():
            f.write(f"{row['metric_name']}:\n")
            f.write(f"  PINN: {row['pinn_value']:.6f}\n")
            f.write(f"  MC:   {row['mc_value']:.6f}\n")
            f.write(f"  Difference: {row['difference']:.6f} ({row['relative_difference_pct']:.2f}%)\n\n")
        
        f.write("\n2. ERROR DISTRIBUTION\n")
        f.write("-" * 80 + "\n")
        f.write(f"Mean: {np.mean(rel_errors):.2f}%\n")
        f.write(f"Median: {np.median(rel_errors):.2f}%\n")
        f.write(f"Std: {np.std(rel_errors):.2f}%\n")
        f.write(f"95th percentile: {np.percentile(rel_errors, 95):.2f}%\n")
        f.write(f"99th percentile: {np.percentile(rel_errors, 99):.2f}%\n")
        
        f.write("\n3. COMPUTATIONAL PERFORMANCE\n")
        f.write("-" * 80 + "\n")
        if len(speedup) > 0:
            f.write(f"Speedup: {speedup.iloc[0]['value']:.1f}x faster than MC\n")
    
    print(f"\n  ✓ Validation report saved to: {report_file}")
    
    print("\n" + "="*80)
    print("VALIDATION REPORT COMPLETE")
    print("="*80)
    print(f"\nReport saved to: {output_dir}")
    print(f"  - validation_report.txt: Text report")
    print(f"  - figures/: Visualization plots")


def main():
    parser = argparse.ArgumentParser(description='Generate comprehensive validation report')
    parser.add_argument('--results-dir', type=str, default='results',
                       help='Directory containing evaluation results')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Directory to save validation report')
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    generate_validation_report(results_dir, output_dir)


if __name__ == '__main__':
    main()

