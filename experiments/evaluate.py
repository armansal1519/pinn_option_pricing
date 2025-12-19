"""
Evaluation script for trained PINN model.
"""

import argparse
import sys
from pathlib import Path
import torch
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.models.pinn import PINN
from src.pde.black_scholes import BlackScholesPDE
from src.pde.boundary_conditions import BoundaryConditions
from src.data.data_utils import DataPreprocessor
from src.evaluation.metrics import PricingMetrics
from src.evaluation.greeks import GreeksCalculator
from src.visualization.plots import PlotGenerator


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained PINN model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='src/config/config.yaml', help='Path to config file')
    parser.add_argument('--num-test-points', type=int, default=1000, help='Number of test points')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup device
    device = torch.device('cuda' if (config.get('device') == 'cuda' and torch.cuda.is_available()) else 'cpu')
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Reconstruct model
    model_config = config['model']
    num_assets = config['data']['num_assets']
    
    model = PINN(
        input_dim=num_assets + 1,
        hidden_layers=model_config['hidden_layers'],
        activation=model_config['activation'],
        use_residual=model_config.get('use_residual', False),
        weight_init=model_config.get('weight_init', 'xavier')
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Setup data preprocessor
    norm_config = config['data']['normalization']
    preprocessor = DataPreprocessor(
        S_min=norm_config.get('S_min', 0.0),
        S_max=norm_config.get('S_max', 200.0),
        t_min=norm_config.get('t_min', 0.0),
        t_max=norm_config.get('t_max', 1.0),
        normalize_inputs=norm_config.get('normalize_inputs', True)
    )
    
    # Generate test points
    from src.data.synthetic_data import SyntheticDataGenerator
    generator = SyntheticDataGenerator(num_assets=num_assets)
    S_test, t_test = generator.generate_test_points(
        S_min=norm_config.get('S_min', 0.0),
        S_max=norm_config.get('S_max', 200.0),
        t_min=norm_config.get('t_min', 0.0),
        t_max=norm_config.get('t_max', 1.0),
        num_points=args.num_test_points,
        seed=42
    )
    
    # Convert to tensors and predict
    S_test_tensor = torch.FloatTensor(S_test).to(device)
    t_test_tensor = torch.FloatTensor(t_test).to(device)
    
    inputs = preprocessor.prepare_inputs(S_test, t_test).to(device)
    with torch.no_grad():
        predicted_prices = model(inputs).cpu().numpy().flatten()
    
    # Compute boundary condition values for comparison (at expiry)
    boundary_conditions = BoundaryConditions(
        option_type=config['option']['type'],
        payoff_type=config['option']['payoff_type'],
        strike=config['option']['strike'],
        maturity=config['option']['maturity'],
        num_assets=num_assets,
        rainbow_type=config['option'].get('rainbow_type'),
        averaging_type=config['option'].get('averaging_type'),
        weights=config['option'].get('weights'),
        device=str(device)
    )
    
    # For test points at expiry, compute actual payoffs
    expiry_mask = np.abs(t_test - config['option']['maturity']) < 1e-6
    if np.any(expiry_mask):
        S_expiry = torch.FloatTensor(S_test[expiry_mask]).to(device)
        actual_payoffs = boundary_conditions.payoff_at_expiry(S_expiry).cpu().numpy()
        predicted_at_expiry = predicted_prices[expiry_mask]
        
        # Compute metrics
        metrics = PricingMetrics.compute_all_metrics(predicted_at_expiry, actual_payoffs)
        print("\nEvaluation Metrics (at expiry):")
        for metric_name, metric_value in metrics.items():
            print(f"  {metric_name}: {metric_value:.6f}")
    
    # Compute Greeks
    print("\nComputing Greeks...")
    greeks_calc = GreeksCalculator(model, device=str(device))
    
    # Sample points for Greeks
    S_greeks = torch.FloatTensor(S_test[:100]).to(device)
    t_greeks = torch.FloatTensor(t_test[:100]).to(device)
    
    greeks = greeks_calc.compute_all_greeks(
        S_greeks,
        t_greeks,
        sigma=torch.FloatTensor(np.ones(num_assets) * 0.2).to(device),
        r=0.05
    )
    
    print("Greeks computed:")
    for greek_name, greek_values in greeks.items():
        if isinstance(greek_values, torch.Tensor):
            if greek_values.ndim > 1:
                print(f"  {greek_name}: shape {greek_values.shape}, mean={greek_values.mean().item():.6f}")
            else:
                print(f"  {greek_name}: mean={greek_values.mean().item():.6f}, std={greek_values.std().item():.6f}")
    
    # Generate plots
    figures_dir = Path(config['paths']['figures_dir'])
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    if np.any(expiry_mask):
        PlotGenerator.plot_predicted_vs_actual(
            predicted_at_expiry,
            actual_payoffs,
            method_name="PINN",
            save_path=figures_dir / 'evaluation_predicted_vs_actual.png',
            show=False
        )
    
    print(f"\nFigures saved to: {figures_dir}")


if __name__ == '__main__':
    main()




