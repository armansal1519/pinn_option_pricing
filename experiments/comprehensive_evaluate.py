"""
Comprehensive evaluation script comparing PINN with Monte Carlo baseline.
Generates detailed CSV with predictions, errors, and computational metrics.
"""

import argparse
import sys
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import time

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.models.pinn import PINN
from src.pde.black_scholes import BlackScholesPDE
from src.pde.boundary_conditions import BoundaryConditions
from src.data.market_data import MarketDataDownloader
from src.data.synthetic_data import SyntheticDataGenerator
from src.data.data_utils import DataPreprocessor
from src.benchmarks.monte_carlo import MonteCarloPricer
from src.evaluation.metrics import PricingMetrics, ComputationalMetrics
from src.evaluation.greeks import GreeksCalculator


def generate_test_points(
    num_assets: int,
    num_points: int = 1000,
    S_min: float = 50.0,
    S_max: float = 150.0,
    t_min: float = 0.0,
    t_max: float = 1.0,
    strike: float = 100.0,
    seed: int = 42
) -> tuple:
    """
    Generate diverse test points with different moneyness and time-to-expiry.
    
    Returns:
        Tuple of (S_points, t_points, moneyness_categories)
    """
    np.random.seed(seed)
    
    # Generate asset prices
    S_points = np.random.uniform(S_min, S_max, size=(num_points, num_assets))
    
    # Generate time points (more near expiry for better BC testing)
    t_points = np.concatenate([
        np.random.uniform(t_min, t_max * 0.5, size=num_points // 3),  # Early times
        np.random.uniform(t_max * 0.5, t_max * 0.9, size=num_points // 3),  # Mid times
        np.random.uniform(t_max * 0.9, t_max, size=num_points - 2 * (num_points // 3))  # Near expiry
    ])
    np.random.shuffle(t_points)
    
    # Calculate moneyness (for rainbow max call: use max(S) / K)
    max_S = np.max(S_points, axis=1)
    moneyness = max_S / strike
    moneyness_categories = np.where(
        moneyness > 1.05, 'ITM',
        np.where(moneyness < 0.95, 'OTM', 'ATM')
    )
    
    return S_points, t_points, moneyness_categories


def main():
    parser = argparse.ArgumentParser(description='Comprehensive PINN evaluation vs Monte Carlo')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth', 
                       help='Path to trained PINN checkpoint')
    parser.add_argument('--config', type=str, default='src/config/config.yaml', 
                       help='Path to config file')
    parser.add_argument('--num-test-points', type=int, default=1000, 
                       help='Number of test points')
    parser.add_argument('--mc-simulations', type=int, default=100000, 
                       help='Number of MC simulations per point')
    parser.add_argument('--quick-test', action='store_true',
                       help='Quick test with small subset (10 points, 10000 simulations)')
    parser.add_argument('--output-dir', type=str, default='results', 
                       help='Output directory for CSV files')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    device = torch.device('cuda' if (config.get('device') == 'cuda' and torch.cuda.is_available()) else 'cpu')
    
    # Quick test mode
    if args.quick_test:
        args.num_test_points = 10
        args.mc_simulations = 10000
        print("="*80)
        print("QUICK TEST MODE (10 points, 10000 MC simulations)")
        print("="*80)
    else:
        print("="*80)
        print("COMPREHENSIVE PINN EVALUATION")
        print("="*80)
    
    # Load model
    print("\n1. Loading trained model...")
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        return
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = config['model']
    num_assets = config['data']['num_assets']
    
    model = PINN(
        input_dim=num_assets + 1,
        hidden_layers=model_config['hidden_layers'],
        activation=model_config['activation'],
        use_residual=model_config.get('use_residual', False),
        weight_init=model_config.get('weight_init', 'xavier'),
        use_adaptive_activation=model_config.get('use_adaptive_activation', False),
        use_fourier=model_config.get('use_fourier', False),
        num_fourier_features=model_config.get('num_fourier_features', 64),
        fourier_scale=model_config.get('fourier_scale', 1.0),
        learnable_fourier=model_config.get('learnable_fourier', False),
        use_hard_bc=model_config.get('use_hard_bc', False),
        boundary_conditions=None
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"  Model loaded from epoch {checkpoint.get('epoch', 'unknown')}")
    print(f"  Best loss: {checkpoint.get('best_loss', 'unknown'):.6f}")
    
    # Setup data preprocessor
    norm_config = config['data']['normalization']
    preprocessor = DataPreprocessor(
        S_min=norm_config.get('S_min', 0.0),
        S_max=norm_config.get('S_max', 200.0),
        t_min=norm_config.get('t_min', 0.0),
        t_max=norm_config.get('t_max', 1.0),
        normalize_inputs=norm_config.get('normalize_inputs', True)
    )
    
    # Get market parameters
    # Use synthetic data for fair comparison (same as training distribution)
    print("\n2. Loading market parameters...")
    use_synthetic_for_eval = args.use_synthetic or not config['data'].get('use_market_data', False)
    
    if use_synthetic_for_eval:
        print("  Using synthetic data for fair comparison with training distribution")
        generator = SyntheticDataGenerator(num_assets=num_assets)
        params = generator.generate_parameters(seed=config.get('random_seed', 42))
        volatilities = params['sigma']
        r = params['r']
        correlation_matrix = params['correlation_matrix']
    else:
        market_config = config['data']['market_data']
        downloader = MarketDataDownloader(
            symbols=market_config['symbols'][:num_assets],
            start_date=market_config['start_date'],
            end_date=market_config['end_date']
        )
        data_dir = Path(config['paths']['data_dir'])
        if (data_dir / 'metadata.pkl').exists():
            downloader.load_data(data_dir)
        else:
            downloader.download_data()
            downloader.calculate_volatility()
            downloader.calculate_correlation_matrix()
        
        volatilities = np.array([downloader.volatilities[symbol] 
                                for symbol in market_config['symbols'][:num_assets]])
        r = downloader.get_risk_free_rate(
            source=market_config.get('risk_free_rate_source', 'treasury'),
            constant_rate=market_config.get('risk_free_rate_constant', 0.05)
        )
        correlation_matrix = downloader.correlation_matrix
    
    option_config = config['option']
    K = option_config['strike']
    T = option_config['maturity']
    
    print(f"  Volatilities: {volatilities}")
    print(f"  Risk-free rate: {r:.4f}")
    print(f"  Strike: {K}, Maturity: {T}")
    
    # Generate test points
    print(f"\n3. Generating {args.num_test_points} test points...")
    S_test, t_test, moneyness_cats = generate_test_points(
        num_assets=num_assets,
        num_points=args.num_test_points,
        S_min=norm_config.get('S_min', 0.0),
        S_max=norm_config.get('S_max', 200.0),
        t_min=norm_config.get('t_min', 0.0),
        t_max=T,
        strike=K,
        seed=42
    )
    
    # PINN predictions
    print("\n4. Computing PINN predictions...")
    S_test_tensor = torch.FloatTensor(S_test).to(device)
    t_test_tensor = torch.FloatTensor(t_test).to(device)
    inputs = preprocessor.prepare_inputs(S_test, t_test).to(device)
    
    start_time = time.time()
    with torch.no_grad():
        pinn_prices = model(inputs).cpu().numpy().flatten()
        # Ensure non-negative predictions (options cannot be negative)
        pinn_prices = np.maximum(pinn_prices, 0.0)
    pinn_time_total = time.time() - start_time
    pinn_time_per_point = pinn_time_total / len(S_test)
    
    print(f"  Average PINN price: {np.mean(pinn_prices):.4f}")
    print(f"  Total inference time: {pinn_time_total:.4f}s")
    print(f"  Time per prediction: {pinn_time_per_point*1000:.4f}ms")
    
    # Monte Carlo baseline
    print(f"\n5. Computing Monte Carlo baseline ({args.mc_simulations} simulations per point)...")
    print("  This may take several minutes...")
    mc_pricer = MonteCarloPricer(
        num_simulations=args.mc_simulations,
        num_time_steps=252,
        use_quasi_monte_carlo=True,
        use_variance_reduction=True
    )
    
    mc_prices = []
    mc_std_errors = []
    mc_times = []
    
    for i in range(len(S_test)):
        if (i + 1) % 100 == 0:
            print(f"    Progress: {i+1}/{len(S_test)} ({100*(i+1)/len(S_test):.1f}%)")
        
        mc_start = time.time()
        mc_price, mc_std, _ = mc_pricer.price(
            S0=S_test[i],
            sigma=volatilities,
            r=r,
            T=max(t_test[i], 0.01),  # Avoid t=0
            K=K,
            correlation_matrix=correlation_matrix,
            option_type=option_config['type'],
            payoff_type=option_config['payoff_type'],
            rainbow_type=option_config.get('rainbow_type'),
            averaging_type=option_config.get('averaging_type'),
            weights=option_config.get('weights'),
            seed=42 + i
        )
        mc_time = time.time() - mc_start
        
        mc_prices.append(mc_price)
        mc_std_errors.append(mc_std)
        mc_times.append(mc_time)
    
    mc_prices = np.array(mc_prices)
    mc_std_errors = np.array(mc_std_errors)
    mc_times = np.array(mc_times)
    
    # Filter out NaN/Inf values for statistics
    valid_mask = np.isfinite(mc_prices) & (mc_prices >= 0) & np.isfinite(mc_std_errors)
    if np.sum(valid_mask) == 0:
        print("  ERROR: All MC prices are invalid!")
        return
    elif np.sum(valid_mask) < len(mc_prices):
        print(f"  Warning: {len(mc_prices) - np.sum(valid_mask)} invalid MC prices filtered out")
        mc_prices = mc_prices[valid_mask]
        mc_std_errors = mc_std_errors[valid_mask]
        mc_times = mc_times[valid_mask]
        pinn_prices = pinn_prices[valid_mask]
        S_test = S_test[valid_mask]
        t_test = t_test[valid_mask]
        moneyness_cats = moneyness_cats[valid_mask]
    
    print(f"  Average MC price: {np.mean(mc_prices):.4f}")
    print(f"  Average MC std error: {np.mean(mc_std_errors):.6f}")
    print(f"  Average MC time per point: {np.mean(mc_times):.4f}s")
    print(f"  Valid MC prices: {len(mc_prices)}/{len(valid_mask) if 'valid_mask' in locals() else len(mc_prices)}")
    
    # Compute errors
    print("\n6. Computing error metrics...")
    # Clip negative PINN prices to zero (options can't be negative)
    if np.any(pinn_prices < 0):
        num_negative = np.sum(pinn_prices < 0)
        print(f"  Warning: {num_negative} negative PINN prices clipped to zero")
        pinn_prices = np.maximum(pinn_prices, 0.0)
    
    absolute_errors = np.abs(pinn_prices - mc_prices)
    # Avoid division by zero or very small values
    relative_errors = np.where(
        mc_prices > 1e-8,
        absolute_errors / mc_prices,
        absolute_errors  # Use absolute error if price is too small
    )
    relative_errors_pct = np.clip(relative_errors * 100, 0, 1e6)  # Clip extreme values
    
    # Overall metrics
    overall_metrics = PricingMetrics.compute_all_metrics(pinn_prices, mc_prices)
    
    print(f"  MSE: {overall_metrics['mse']:.6f}")
    print(f"  MAE: {overall_metrics['mae']:.4f}")
    print(f"  RMSE: {overall_metrics['rmse']:.4f}")
    print(f"  Mean relative error: {overall_metrics['mean_relative_error']*100:.2f}%")
    print(f"  Max relative error: {overall_metrics['max_relative_error']*100:.2f}%")
    
    # Speedup
    speedup = np.mean(mc_times) / pinn_time_per_point
    print(f"\n7. Computational Performance:")
    print(f"  PINN speedup: {speedup:.1f}x faster than MC")
    
    # Prepare CSV data
    print("\n8. Preparing CSV export...")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create detailed results DataFrame
    results_data = {
        'test_id': np.arange(len(S_test)),
        'moneyness_category': moneyness_cats,
        'time_to_expiry': T - t_test,
    }
    
    # Add asset prices
    for i in range(num_assets):
        results_data[f'S{i+1}'] = S_test[:, i]
    
    results_data.update({
        't': t_test,
        'strike': np.full(len(S_test), K),
        'maturity': np.full(len(S_test), T),
        'pinn_price': pinn_prices,
        'mc_price': mc_prices,
        'mc_std_error': mc_std_errors,
        'absolute_error': absolute_errors,
        'relative_error': relative_errors,
        'relative_error_pct': relative_errors_pct,
        'pinn_time_ms': np.full(len(S_test), pinn_time_per_point * 1000),
        'mc_time_ms': mc_times * 1000,
        'speedup_factor': mc_times / pinn_time_per_point
    })
    
    df_results = pd.DataFrame(results_data)
    
    # Save detailed results
    results_csv = output_dir / 'evaluation_results.csv'
    df_results.to_csv(results_csv, index=False)
    print(f"  Detailed results saved to: {results_csv}")
    
    # Create summary statistics
    print("\n9. Computing summary statistics...")
    summary_data = []
    
    # Overall statistics
    # Safe division for MC std error relative to price
    mc_std_rel = np.where(mc_prices > 1e-8, mc_std_errors / mc_prices, 0.0) * 100
    mc_std_rel_mean = np.mean(mc_std_rel[np.isfinite(mc_std_rel)])
    mc_std_rel_max = np.max(mc_std_rel[np.isfinite(mc_std_rel)]) if np.any(np.isfinite(mc_std_rel)) else 0.0
    
    summary_data.append({
        'category': 'overall',
        'metric_name': 'mean_relative_error_pct',
        'pinn_value': overall_metrics['mean_relative_error'] * 100,
        'mc_value': mc_std_rel_mean,
        'difference': overall_metrics['mean_relative_error'] * 100 - mc_std_rel_mean,
        'relative_difference_pct': (overall_metrics['mean_relative_error'] * 100) / (mc_std_rel_mean + 1e-8) * 100
    })
    
    summary_data.append({
        'category': 'overall',
        'metric_name': 'max_relative_error_pct',
        'pinn_value': overall_metrics['max_relative_error'] * 100,
        'mc_value': mc_std_rel_max,
        'difference': overall_metrics['max_relative_error'] * 100 - mc_std_rel_max,
        'relative_difference_pct': (overall_metrics['max_relative_error'] * 100) / (mc_std_rel_max + 1e-8) * 100
    })
    
    summary_data.append({
        'category': 'overall',
        'metric_name': 'mae',
        'pinn_value': overall_metrics['mae'],
        'mc_value': np.mean(mc_std_errors),
        'difference': overall_metrics['mae'] - np.mean(mc_std_errors),
        'relative_difference_pct': (overall_metrics['mae'] - np.mean(mc_std_errors)) / (np.mean(mc_std_errors) + 1e-8) * 100
    })
    
    summary_data.append({
        'category': 'overall',
        'metric_name': 'rmse',
        'pinn_value': overall_metrics['rmse'],
        'mc_value': np.sqrt(np.mean(mc_std_errors**2)),
        'difference': overall_metrics['rmse'] - np.sqrt(np.mean(mc_std_errors**2)),
        'relative_difference_pct': (overall_metrics['rmse'] - np.sqrt(np.mean(mc_std_errors**2))) / (np.sqrt(np.mean(mc_std_errors**2)) + 1e-8) * 100
    })
    
    summary_data.append({
        'category': 'overall',
        'metric_name': 'avg_speedup',
        'pinn_value': speedup,
        'mc_value': 1.0,
        'difference': speedup - 1.0,
        'relative_difference_pct': (speedup - 1.0) / 1.0 * 100
    })
    
    # By moneyness
    for moneyness in ['ITM', 'ATM', 'OTM']:
        mask = moneyness_cats == moneyness
        if np.any(mask):
            subset_pinn = pinn_prices[mask]
            subset_mc = mc_prices[mask]
            subset_errors = relative_errors_pct[mask]
            
            summary_data.append({
                'category': f'by_moneyness_{moneyness}',
                'metric_name': 'mean_relative_error_pct',
                'pinn_value': np.mean(subset_errors),
                'mc_value': np.mean(mc_std_errors[mask] / mc_prices[mask]) * 100,
                'difference': np.mean(subset_errors) - np.mean(mc_std_errors[mask] / mc_prices[mask]) * 100,
                'relative_difference_pct': np.mean(subset_errors) / (np.mean(mc_std_errors[mask] / mc_prices[mask]) * 100 + 1e-8) * 100
            })
            
            summary_data.append({
                'category': f'by_moneyness_{moneyness}',
                'metric_name': 'max_relative_error_pct',
                'pinn_value': np.max(subset_errors),
                'mc_value': np.max(mc_std_errors[mask] / mc_prices[mask]) * 100,
                'difference': np.max(subset_errors) - np.max(mc_std_errors[mask] / mc_prices[mask]) * 100,
                'relative_difference_pct': np.max(subset_errors) / (np.max(mc_std_errors[mask] / mc_prices[mask]) * 100 + 1e-8) * 100
            })
    
    # By time-to-expiry (early, mid, late)
    time_bins = [
        ('early', (T * 0.5, T)),
        ('mid', (T * 0.1, T * 0.5)),
        ('late', (0.0, T * 0.1))
    ]
    
    for bin_name, (t_min, t_max) in time_bins:
        mask = (t_test >= t_min) & (t_test <= t_max)
        if np.any(mask):
            subset_errors = relative_errors_pct[mask]
            
            # Safe division for MC std error
            mc_time_prices = mc_prices[mask]
            mc_time_std = mc_std_errors[mask]
            mc_time_rel = np.where(mc_time_prices > 1e-8, mc_time_std / mc_time_prices, 0.0) * 100
            mc_time_rel_mean = np.mean(mc_time_rel[np.isfinite(mc_time_rel)]) if np.any(np.isfinite(mc_time_rel)) else 0.0
            
            summary_data.append({
                'category': f'by_time_{bin_name}',
                'metric_name': 'mean_relative_error_pct',
                'pinn_value': np.mean(subset_errors),
                'mc_value': mc_time_rel_mean,
                'difference': np.mean(subset_errors) - mc_time_rel_mean,
                'relative_difference_pct': np.mean(subset_errors) / (mc_time_rel_mean + 1e-8) * 100
            })
    
    df_summary = pd.DataFrame(summary_data)
    summary_csv = output_dir / 'baseline_comparison.csv'
    df_summary.to_csv(summary_csv, index=False)
    print(f"  Summary statistics saved to: {summary_csv}")
    
    # Performance summary
    performance_summary = {
        'metric': [
            'total_test_points',
            'mean_relative_error_pct',
            'max_relative_error_pct',
            'mae',
            'rmse',
            'avg_speedup',
            'pinn_avg_time_ms',
            'mc_avg_time_ms',
            'best_epoch',
            'best_loss'
        ],
        'value': [
            len(S_test),
            overall_metrics['mean_relative_error'] * 100,
            overall_metrics['max_relative_error'] * 100,
            overall_metrics['mae'],
            overall_metrics['rmse'],
            speedup,
            pinn_time_per_point * 1000,
            np.mean(mc_times) * 1000,
            checkpoint.get('best_epoch', 'unknown'),
            checkpoint.get('best_loss', 'unknown')
        ]
    }
    
    df_performance = pd.DataFrame(performance_summary)
    performance_csv = output_dir / 'performance_summary.csv'
    df_performance.to_csv(performance_csv, index=False)
    print(f"  Performance summary saved to: {performance_csv}")
    
    # Boundary condition check at expiry
    print("\n10. Boundary condition check at expiry...")
    boundary_conditions = BoundaryConditions(
        option_type=option_config['type'],
        payoff_type=option_config['payoff_type'],
        strike=K,
        maturity=T,
        num_assets=num_assets,
        rainbow_type=option_config.get('rainbow_type'),
        averaging_type=option_config.get('averaging_type'),
        weights=option_config.get('weights'),
        device=str(device)
    )
    
    expiry_mask = np.abs(t_test - T) < 0.01
    if np.any(expiry_mask):
        S_expiry = torch.FloatTensor(S_test[expiry_mask]).to(device)
        actual_payoffs = boundary_conditions.payoff_at_expiry(S_expiry).cpu().numpy()
        predicted_at_expiry = pinn_prices[expiry_mask]
        
        expiry_metrics = PricingMetrics.compute_all_metrics(predicted_at_expiry, actual_payoffs)
        print(f"  Points at expiry: {len(actual_payoffs)}")
        print(f"  MSE: {expiry_metrics['mse']:.6f}")
        print(f"  MAE: {expiry_metrics['mae']:.4f}")
        print(f"  Mean relative error: {expiry_metrics['mean_relative_error']*100:.2f}%")
        
        # Add to results
        expiry_data = {
            'test_id': np.arange(len(actual_payoffs)),
            'S1': S_test[expiry_mask, 0] if num_assets >= 1 else [0],
            't': t_test[expiry_mask],
            'pinn_price': predicted_at_expiry,
            'actual_payoff': actual_payoffs,
            'absolute_error': np.abs(predicted_at_expiry - actual_payoffs),
            'relative_error_pct': np.abs(predicted_at_expiry - actual_payoffs) / (actual_payoffs + 1e-8) * 100
        }
        if num_assets >= 2:
            expiry_data['S2'] = S_test[expiry_mask, 1]
        
        df_expiry = pd.DataFrame(expiry_data)
        expiry_csv = output_dir / 'bc_expiry_check.csv'
        df_expiry.to_csv(expiry_csv, index=False)
        print(f"  Expiry BC check saved to: {expiry_csv}")
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print("="*80)
    print(f"\nResults saved to: {output_dir}")
    print(f"  - evaluation_results.csv: Detailed predictions and errors")
    print(f"  - baseline_comparison.csv: Aggregate comparison statistics")
    print(f"  - performance_summary.csv: Overall performance metrics")
    try:
        if Path(output_dir / 'greeks_comparison.csv').exists():
            print(f"  - greeks_comparison.csv: Greeks (Delta, Gamma, Vega, Theta)")
    except:
        pass
    if np.any(expiry_mask):
        print(f"  - bc_expiry_check.csv: Boundary condition check at expiry")
    print("\nSummary:")
    print(f"  Mean relative error: {overall_metrics['mean_relative_error']*100:.2f}%")
    print(f"  Max relative error: {overall_metrics['max_relative_error']*100:.2f}%")
    print(f"  Speedup: {speedup:.1f}x faster than MC")


if __name__ == '__main__':
    main()

