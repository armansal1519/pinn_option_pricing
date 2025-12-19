"""
Quick evaluation script to compare PINN with Monte Carlo.
"""

import sys
from pathlib import Path
import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.models.pinn import PINN
from src.data.data_utils import DataPreprocessor
from src.pde.boundary_conditions import BoundaryConditions
from src.benchmarks.monte_carlo import MonteCarloPricer
from src.evaluation.metrics import PricingMetrics
from src.visualization.plots import PlotGenerator


def main():
    config = load_config('src/config/config.yaml')
    device = torch.device('cuda' if (torch.cuda.is_available() and config.get('device') == 'cuda') else 'cpu')
    
    # Load model
    checkpoint_path = Path('checkpoints/best_model.pth')
    if not checkpoint_path.exists():
        print("ERROR: No trained model found. Please train a model first using:")
        print("  python experiments/train_pinn.py")
        return
    
    print("Loading trained model...")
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
        boundary_conditions=None  # Not needed for evaluation
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded from epoch {checkpoint.get('epoch', 'unknown')}")
    print(f"Best loss: {checkpoint.get('best_loss', 'unknown'):.4f}\n")
    
    # Setup data
    preprocessor = DataPreprocessor(
        S_min=config['data']['normalization'].get('S_min', 0.0),
        S_max=config['data']['normalization'].get('S_max', 200.0),
        t_min=config['data']['normalization'].get('t_min', 0.0),
        t_max=config['data']['normalization'].get('t_max', 1.0),
        normalize_inputs=config['data']['normalization'].get('normalize_inputs', True)
    )
    
    # Get market parameters
    from src.data.market_data import MarketDataDownloader
    market_config = config['data']['market_data']
    downloader = MarketDataDownloader(
        symbols=market_config['symbols'][:num_assets],
        start_date=market_config['start_date'],
        end_date=market_config['end_date']
    )
    
    # Load or download data
    data_dir = Path(config['paths']['data_dir'])
    if (data_dir / 'metadata.pkl').exists():
        downloader.load_data(data_dir)
    else:
        downloader.download_data()
        downloader.calculate_volatility()
        downloader.calculate_correlation_matrix()
    
    S0 = downloader.get_current_prices()[:num_assets]
    volatilities = np.array([downloader.volatilities[symbol] for symbol in market_config['symbols'][:num_assets]])
    r = downloader.get_risk_free_rate(
        source=market_config.get('risk_free_rate_source', 'treasury'),
        constant_rate=market_config.get('risk_free_rate_constant', 0.05)
    )
    correlation_matrix = downloader.correlation_matrix
    
    option_config = config['option']
    K = option_config['strike']
    T = option_config['maturity']
    
    print("="*60)
    print("EVALUATION SETUP")
    print("="*60)
    print(f"Initial prices (S0): {S0}")
    print(f"Volatilities (σ): {volatilities}")
    print(f"Risk-free rate (r): {r:.4f}")
    print(f"Strike (K): {K}")
    print(f"Maturity (T): {T}")
    print(f"Option type: {option_config['type']} {option_config['payoff_type']}")
    print("="*60)
    
    # Test points
    print("\nGenerating test points...")
    from src.data.synthetic_data import SyntheticDataGenerator
    generator = SyntheticDataGenerator(num_assets=num_assets)
    S_test, t_test = generator.generate_test_points(
        S_min=80.0, S_max=150.0, t_min=0.0, t_max=T,
        num_points=100, seed=42
    )
    
    # PINN predictions
    print("\n1. PINN Predictions...")
    import time
    S_test_tensor = torch.FloatTensor(S_test).to(device)
    t_test_tensor = torch.FloatTensor(t_test).to(device)
    inputs = preprocessor.prepare_inputs(S_test, t_test).to(device)
    
    start_time = time.time()
    with torch.no_grad():
        pinn_prices = model(inputs).cpu().numpy().flatten()
    pinn_time = time.time() - start_time
    
    print(f"  Average PINN price: {np.mean(pinn_prices):.4f}")
    print(f"  Inference time for {len(S_test)} points: {pinn_time*1000:.2f}ms")
    print(f"  Time per prediction: {pinn_time/len(S_test)*1000:.4f}ms")
    
    # Monte Carlo benchmark
    print("\n2. Monte Carlo Benchmark...")
    mc_config = config['benchmark']['monte_carlo']
    mc_pricer = MonteCarloPricer(
        num_simulations=mc_config['num_simulations'],
        num_time_steps=mc_config['num_time_steps'],
        use_quasi_monte_carlo=mc_config.get('use_quasi_monte_carlo', True),
        use_variance_reduction=mc_config.get('use_variance_reduction', True)
    )
    
    # Use faster MC settings for quick evaluation
    mc_pricer_fast = MonteCarloPricer(
        num_simulations=100000,  # Reduced for faster evaluation
        num_time_steps=100,
        use_quasi_monte_carlo=True,
        use_variance_reduction=True
    )
    
    # MC for test points (sample a few for comparison)
    mc_prices = []
    mc_times = []
    num_mc_samples = min(5, len(S_test))  # Compare on small subset for speed
    
    print(f"  Computing MC prices for {num_mc_samples} test points (this may take a minute)...")
    for i in range(num_mc_samples):
        mc_price, mc_std, mc_time = mc_pricer_fast.price(
            S0=S_test[i],
            sigma=volatilities,
            r=r,
            T=t_test[i] if t_test[i] > 0.01 else T,
            K=K,
            correlation_matrix=correlation_matrix,
            option_type=option_config['type'],
            payoff_type=option_config['payoff_type'],
            rainbow_type=option_config.get('rainbow_type'),
            averaging_type=option_config.get('averaging_type'),
            weights=option_config.get('weights'),
            seed=42+i
        )
        mc_prices.append(mc_price)
        mc_times.append(mc_time)
        print(f"    Point {i+1}/{num_mc_samples}: MC price={mc_price:.4f} ± {mc_std:.4f}, time={mc_time:.2f}s")
    
    mc_prices = np.array(mc_prices)
    mc_avg_time = np.mean(mc_times)
    
    print(f"  Average MC price (on {num_mc_samples} samples): {np.mean(mc_prices):.4f}")
    print(f"  Average MC time per price: {mc_avg_time:.4f}s")
    # Calculate average std error
    mc_std_errors = []
    for i in range(num_mc_samples):
        _, mc_std, _ = mc_pricer.price(
            S0=S_test[i], sigma=volatilities, r=r, T=max(t_test[i], 0.01), K=K,
            correlation_matrix=correlation_matrix, option_type=option_config['type'],
            payoff_type=option_config['payoff_type'], rainbow_type=option_config.get('rainbow_type'),
            seed=42+i
        )
        mc_std_errors.append(mc_std)
    print(f"  Average MC std error: {np.mean(mc_std_errors):.6f}")
    
    # Compare on subset
    pinn_subset = pinn_prices[:num_mc_samples]
    
    print("\n3. Comparison (on sample points)...")
    metrics = PricingMetrics.compute_all_metrics(pinn_subset, mc_prices)
    print(f"  MSE: {metrics['mse']:.6f}")
    print(f"  MAE: {metrics['mae']:.4f}")
    print(f"  RMSE: {metrics['rmse']:.4f}")
    print(f"  Mean relative error: {metrics['mean_relative_error']*100:.2f}%")
    print(f"  Max relative error: {metrics['max_relative_error']*100:.2f}%")
    
    # Speedup
    speedup = mc_avg_time / (pinn_time / len(S_test))
    print(f"\n4. Computational Speedup:")
    print(f"  PINN is ~{speedup:.1f}x faster per prediction")
    
    # Boundary condition check
    print("\n5. Boundary Condition Check (at expiry)...")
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
    
    # Points at expiry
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
    
    # Save comparison plot
    print("\n6. Generating comparison plots...")
    figures_dir = Path(config['paths']['figures_dir'])
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    PlotGenerator.plot_predicted_vs_actual(
        pinn_subset,
        mc_prices,
        method_name="PINN",
        save_path=figures_dir / 'pinn_vs_mc_comparison.png',
        show=False
    )
    
    print(f"\nFigures saved to: {figures_dir}")
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)


if __name__ == '__main__':
    main()


