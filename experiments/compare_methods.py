"""
Comparison script for PINN vs benchmark methods.
"""

import argparse
import sys
from pathlib import Path
import torch
import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.models.pinn import PINN
from src.pde.black_scholes import BlackScholesPDE
from src.pde.boundary_conditions import BoundaryConditions
from src.data.market_data import MarketDataDownloader
from src.data.synthetic_data import SyntheticDataGenerator
from src.data.data_utils import DataPreprocessor
from src.benchmarks.monte_carlo import MonteCarloPricer
from src.benchmarks.analytical import AnalyticalPricer
from src.benchmarks.finite_difference import FiniteDifferencePricer
from src.evaluation.metrics import PricingMetrics, ComputationalMetrics
from src.evaluation.comparison import BenchmarkComparison
from src.visualization.plots import PlotGenerator
from src.visualization.figure_generation import FigureGenerator


def main():
    parser = argparse.ArgumentParser(description='Compare PINN with benchmark methods')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to trained PINN checkpoint')
    parser.add_argument('--config', type=str, default='src/config/config.yaml', help='Path to config file')
    parser.add_argument('--dimensions', type=int, nargs='+', default=[1, 2, 5, 10, 20], help='Dimensions to test')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup device
    device = torch.device('cuda' if (config.get('device') == 'cuda' and torch.cuda.is_available()) else 'cpu')
    print(f"Using device: {device}")
    
    # Results storage
    all_results = []
    times_by_dimension = {}
    
    # Test each dimension
    for num_assets in args.dimensions:
        print(f"\n{'='*60}")
        print(f"Testing with {num_assets} assets")
        print(f"{'='*60}")
        
        # Generate test case
        generator = SyntheticDataGenerator(num_assets=num_assets)
        params = generator.generate_parameters(seed=42)
        S0 = params['S0']
        volatilities = params['sigma']
        r = params['r']
        correlation_matrix = params['correlation_matrix']
        
        option_config = config['option']
        K = option_config['strike']
        T = option_config['maturity']
        
        # PINN pricing
        print("\n1. PINN Pricing...")
        try:
            # Load model (use checkpoint from training)
            checkpoint = torch.load(args.checkpoint, map_location=device)
            model_config = config['model']
            
            model = PINN(
                input_dim=num_assets + 1,
                hidden_layers=model_config['hidden_layers'],
                activation=model_config['activation'],
                use_residual=model_config.get('use_residual', False)
            )
            model.load_state_dict(checkpoint['model_state_dict'])
            model = model.to(device)
            model.eval()
            
            # Prepare inputs
            norm_config = config['data']['normalization']
            preprocessor = DataPreprocessor(
                S_min=norm_config.get('S_min', 0.0),
                S_max=norm_config.get('S_max', 200.0),
                t_min=norm_config.get('t_min', 0.0),
                t_max=norm_config.get('t_max', 1.0),
                normalize_inputs=norm_config.get('normalize_inputs', True)
            )
            
            # Predict at initial prices
            S_tensor = torch.FloatTensor(S0).unsqueeze(0).to(device)
            t_tensor = torch.FloatTensor([T]).to(device)
            inputs = preprocessor.prepare_inputs(S0.reshape(1, -1), np.array([T])).to(device)
            
            start_time = torch.cuda.Event(enable_timing=True) if device.type == 'cuda' else None
            end_time = torch.cuda.Event(enable_timing=True) if device.type == 'cuda' else None
            
            if start_time:
                start_time.record()
            else:
                import time
                start_time_cpu = time.time()
            
            with torch.no_grad():
                pinn_price = model(inputs).item()
            
            if end_time:
                end_time.record()
                torch.cuda.synchronize()
                pinn_time = start_time.elapsed_time(end_time) / 1000.0  # Convert to seconds
            else:
                pinn_time = time.time() - start_time_cpu
            
            print(f"  PINN Price: {pinn_price:.6f}, Time: {pinn_time:.4f}s")
            
        except Exception as e:
            print(f"  Error with PINN: {e}")
            pinn_price = None
            pinn_time = None
        
        # Monte Carlo pricing
        print("\n2. Monte Carlo Pricing...")
        mc_config = config['benchmark']['monte_carlo']
        mc_pricer = MonteCarloPricer(
            num_simulations=mc_config['num_simulations'],
            num_time_steps=mc_config['num_time_steps'],
            use_quasi_monte_carlo=mc_config.get('use_quasi_monte_carlo', True),
            use_variance_reduction=mc_config.get('use_variance_reduction', True)
        )
        
        mc_price, mc_std_error, mc_time = mc_pricer.price(
            S0=S0,
            sigma=volatilities,
            r=r,
            T=T,
            K=K,
            correlation_matrix=correlation_matrix,
            option_type=option_config['type'],
            payoff_type=option_config['payoff_type'],
            rainbow_type=option_config.get('rainbow_type'),
            averaging_type=option_config.get('averaging_type'),
            weights=option_config.get('weights')
        )
        print(f"  MC Price: {mc_price:.6f} ± {mc_std_error:.6f}, Time: {mc_time:.4f}s")
        
        # Analytical pricing (if available)
        analytical_price = None
        analytical_time = None
        if num_assets <= 2:
            print("\n3. Analytical Pricing...")
            try:
                import time
                start_time = time.time()
                analytical_pricer = AnalyticalPricer()
                analytical_price = analytical_pricer.price(
                    S0=S0,
                    sigma=volatilities,
                    r=r,
                    T=T,
                    K=K,
                    correlation_matrix=correlation_matrix,
                    option_type=option_config['type'],
                    payoff_type=option_config['payoff_type'],
                    rainbow_type=option_config.get('rainbow_type')
                )
                analytical_time = time.time() - start_time
                if analytical_price is not None:
                    print(f"  Analytical Price: {analytical_price:.6f}, Time: {analytical_time:.6f}s")
                else:
                    print("  No analytical solution available")
            except Exception as e:
                print(f"  Error with analytical: {e}")
        
        # Store results
        result = {
            'dimension': num_assets,
            'method': 'PINN',
            'price': pinn_price,
            'time': pinn_time
        }
        all_results.append(result)
        
        result_mc = {
            'dimension': num_assets,
            'method': 'Monte Carlo',
            'price': mc_price,
            'time': mc_time
        }
        all_results.append(result_mc)
        
        if analytical_price is not None:
            result_analytical = {
                'dimension': num_assets,
                'method': 'Analytical',
                'price': analytical_price,
                'time': analytical_time
            }
            all_results.append(result_analytical)
        
        # Store times for scaling analysis
        if num_assets not in times_by_dimension:
            times_by_dimension[num_assets] = {}
        if pinn_time is not None:
            times_by_dimension[num_assets]['PINN'] = pinn_time
        times_by_dimension[num_assets]['Monte Carlo'] = mc_time
        if analytical_time is not None:
            times_by_dimension[num_assets]['Analytical'] = analytical_time
        
        # Compute errors if benchmark available
        if pinn_price is not None and mc_price is not None:
            error = abs(pinn_price - mc_price)
            relative_error = error / (mc_price + 1e-8)
            print(f"\n  PINN vs MC Error: {error:.6f} ({relative_error*100:.2f}%)")
    
    # Create results DataFrame
    results_df = pd.DataFrame(all_results)
    print("\n" + "="*60)
    print("SUMMARY RESULTS")
    print("="*60)
    print(results_df.to_string(index=False))
    
    # Save results
    results_dir = Path(config['paths']['results_dir'])
    results_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(results_dir / 'comparison_results.csv', index=False)
    
    # Generate comparison plots
    figures_dir = Path(config['paths']['figures_dir'])
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # Scaling plot
    dimensions = sorted(times_by_dimension.keys())
    times_dict = {'PINN': [], 'Monte Carlo': []}
    for dim in dimensions:
        if 'PINN' in times_by_dimension[dim]:
            times_dict['PINN'].append(times_by_dimension[dim]['PINN'])
        else:
            times_dict['PINN'].append(np.nan)
        times_dict['Monte Carlo'].append(times_by_dimension[dim]['Monte Carlo'])
    
    PlotGenerator.plot_scaling_analysis(
        np.array(dimensions),
        {k: np.array(v) for k, v in times_dict.items()},
        save_path=figures_dir / 'scaling_analysis.png',
        show=False
    )
    
    print(f"\nResults saved to: {results_dir}")
    print(f"Figures saved to: {figures_dir}")


if __name__ == '__main__':
    main()




