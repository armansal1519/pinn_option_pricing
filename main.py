"""
Main training script for PINN option pricing.
Consolidated training code in a single file.
"""

import argparse
import sys
from pathlib import Path
import torch
import numpy as np
import yaml
import types

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import load_config
from src.models.pinn import PINN
from src.pde.black_scholes import BlackScholesPDE
from src.pde.boundary_conditions import BoundaryConditions
from src.data.market_data import MarketDataDownloader
from src.data.synthetic_data import SyntheticDataGenerator
from src.data.data_utils import DataPreprocessor
from src.training.loss_functions import PINNLoss
from src.training.trainer import PINNTrainer
from src.visualization.plots import PlotGenerator


def setup_device(config):
    """Setup computation device."""
    if config.get('device') == 'cuda' and torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')


def load_data(config):
    """Load or generate data based on configuration."""
    data_config = config['data']
    num_assets = data_config['num_assets']
    
    if data_config.get('use_market_data', False):
        # Use market data
        market_config = data_config['market_data']
        downloader = MarketDataDownloader(
            symbols=market_config['symbols'][:num_assets],
            start_date=market_config['start_date'],
            end_date=market_config['end_date']
        )
        downloader.download_data()
        downloader.calculate_volatility()
        correlation_matrix = downloader.calculate_correlation_matrix()
        
        # Get current prices and parameters
        S0 = downloader.get_current_prices()[:num_assets]
        volatilities = np.array([downloader.volatilities[symbol] for symbol in market_config['symbols'][:num_assets]])
        r = downloader.get_risk_free_rate(
            source=market_config.get('risk_free_rate_source', 'treasury'),
            constant_rate=market_config.get('risk_free_rate_constant', 0.05)
        )
    else:
        # Use synthetic data
        synth_config = data_config.get('synthetic_data', {})
        generator = SyntheticDataGenerator(
            num_assets=num_assets,
            S0_range=tuple(synth_config.get('S0_range', [80.0, 120.0])),
            sigma_range=tuple(synth_config.get('sigma_range', [0.15, 0.35])),
            r_range=tuple(synth_config.get('r_range', [0.02, 0.06])),
            correlation_matrix=synth_config.get('correlation_matrix')
        )
        params = generator.generate_parameters(seed=config.get('random_seed', 42))
        S0 = params['S0']
        volatilities = params['sigma']
        r = params['r']
        correlation_matrix = params['correlation_matrix']
    
    return S0, volatilities, r, correlation_matrix


def main():
    parser = argparse.ArgumentParser(description='Train PINN for option pricing')
    parser.add_argument('--config', type=str, default='src/config/config.yaml', help='Path to config file')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints', help='Directory to save checkpoints')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup
    device = setup_device(config)
    print(f"Using device: {device}")
    
    # Set random seed
    seed = config.get('random_seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)
    
    # Load data
    print("Loading data...")
    S0, volatilities, r, correlation_matrix = load_data(config)
    print(f"Initial prices: {S0}")
    print(f"Volatilities: {volatilities}")
    print(f"Risk-free rate: {r:.4f}")
    print(f"Correlation matrix:\n{correlation_matrix}")
    
    # Override PDE parameters if specified
    pde_config = config.get('pde', {})
    if pde_config.get('r') is not None:
        r = pde_config['r']
    if pde_config.get('sigma') is not None:
        volatilities = np.array(pde_config['sigma'])
    if pde_config.get('correlation') is not None:
        correlation_matrix = np.array(pde_config['correlation'])
    
    num_assets = len(S0)
    
    # Setup PDE
    pde = BlackScholesPDE(
        r=r,
        sigma=volatilities,
        correlation_matrix=correlation_matrix,
        device=str(device)
    )
    
    # Setup boundary conditions
    option_config = config['option']
    boundary_conditions = BoundaryConditions(
        option_type=option_config['type'],
        payoff_type=option_config['payoff_type'],
        strike=option_config['strike'],
        maturity=option_config['maturity'],
        num_assets=num_assets,
        rainbow_type=option_config.get('rainbow_type'),
        averaging_type=option_config.get('averaging_type'),
        weights=option_config.get('weights'),
        device=str(device)
    )
    
    # Setup data preprocessor
    norm_config = config['data']['normalization']
    preprocessor = DataPreprocessor(
        S_min=norm_config.get('S_min', 0.0),
        S_max=norm_config.get('S_max', 200.0),
        t_min=norm_config.get('t_min', 0.0),
        t_max=norm_config.get('t_max', 1.0),
        normalize_inputs=norm_config.get('normalize_inputs', True)
    )
    
    # Setup model
    model_config = config['model']
    model = PINN(
        input_dim=num_assets + 1,  # assets + time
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
        boundary_conditions=boundary_conditions if model_config.get('use_hard_bc', False) else None
    )
    
    # Setup loss function
    loss_weights = config['training']['loss_weights']
    train_config = config['training']
    loss_fn = PINNLoss(
        lambda_pde=loss_weights['lambda_pde'],
        lambda_bc=loss_weights['lambda_bc'],
        normalize_losses=train_config.get('normalize_losses', True),
        use_gradient_enhanced=train_config.get('use_gradient_enhanced', False),
        lambda_grad=train_config.get('lambda_grad', 0.1)
    )
    
    # Setup trainer (train_config already loaded above)
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup log directory
    log_dir = Path(config['paths'].get('logs_dir', 'logs'))
    log_dir.mkdir(parents=True, exist_ok=True)
    
    trainer = PINNTrainer(
        model=model,
        pde=pde,
        boundary_conditions=boundary_conditions,
        preprocessor=preprocessor,
        loss_fn=loss_fn,
        optimizer=train_config.get('optimizer', 'adam'),
        learning_rate=train_config.get('learning_rate', 0.001),
        lr_scheduler=train_config.get('lr_scheduler'),
        lr_decay_rate=train_config.get('lr_decay_rate', 0.5),
        lr_decay_steps=train_config.get('lr_decay_steps', 10000),
        device=str(device),
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
        use_adaptive_loss=train_config.get('use_adaptive_loss', False),
        use_gradient_clipping=train_config.get('use_gradient_clipping', True),
        gradient_clip_value=train_config.get('gradient_clip_value', 1.0),
        log_frequency=train_config.get('log_frequency', 100),
        use_adaptive_sampling=train_config.get('use_adaptive_sampling', False),
        adaptive_sampling_freq=train_config.get('adaptive_sampling_freq', 2000)
    )
    
    # Train
    print("\nStarting training...")
    collocation_config = config['collocation']
    early_stopping_config = train_config.get('early_stopping', {})
    
    history = trainer.train(
        num_epochs=train_config['epochs'],
        num_interior=collocation_config['num_interior'],
        num_boundary=collocation_config['num_boundary'],
        batch_size_pde=train_config.get('batch_size_pde', 10000),
        batch_size_bc=train_config.get('batch_size_bc', 1000),
        early_stopping=early_stopping_config.get('enabled', False),
        patience=early_stopping_config.get('patience', 5000),
        min_delta=early_stopping_config.get('min_delta', 1e-6),
        checkpoint_freq=train_config.get('checkpoint_freq', 5000),
        verbose=True,
        use_curriculum=train_config.get('use_curriculum', True),
        curriculum_epochs=train_config.get('curriculum_epochs', 20000),
        validation_freq=train_config.get('validation_freq', 1000),
        num_validation_points=train_config.get('num_validation_points', 1000),
        config=config,
        seed=config.get('random_seed', 42)
    )
    
    # Save final model
    trainer.save_checkpoint(train_config['epochs'] - 1, is_best=False)
    
    # Export training history to CSV
    results_dir = Path(config['paths'].get('results_dir', 'results'))
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = trainer.export_training_history_to_csv(results_dir / 'training_history.csv')
    print(f"Training history exported to: {csv_path}")
    
    # Plot convergence
    figures_dir = Path(config['paths']['figures_dir'])
    figures_dir.mkdir(parents=True, exist_ok=True)
    PlotGenerator.plot_convergence(
        history,
        save_path=figures_dir / 'training_convergence.png',
        show=False
    )
    
    print("\nTraining completed!")
    print(f"Final loss: {history['total_loss'][-1]:.6f}")
    print(f"Checkpoints saved to: {checkpoint_dir}")
    print(f"Figures saved to: {figures_dir}")
    print(f"Results saved to: {results_dir}")
    
    # Run comprehensive evaluation if requested
    if '--evaluate' in sys.argv or config.get('auto_evaluate', False):
        print("\n" + "="*80)
        print("RUNNING COMPREHENSIVE EVALUATION")
        print("="*80)
        
        try:
            from experiments.comprehensive_evaluate import main as eval_main
            
            # Create evaluation args
            eval_args = argparse.Namespace(
                checkpoint=str(checkpoint_dir / 'best_model.pth'),
                config=args.config,
                num_test_points=config.get('evaluation', {}).get('num_test_points', 1000),
                mc_simulations=config.get('evaluation', {}).get('mc_simulations', 100000),
                output_dir=str(results_dir)
            )
            
            # Temporarily replace sys.argv for evaluation
            old_argv = sys.argv
            sys.argv = ['comprehensive_evaluate.py'] + [
                '--checkpoint', eval_args.checkpoint,
                '--config', eval_args.config,
                '--num-test-points', str(eval_args.num_test_points),
                '--mc-simulations', str(eval_args.mc_simulations),
                '--output-dir', eval_args.output_dir
            ]
            
            eval_main()
            
            # Restore sys.argv
            sys.argv = old_argv
            
            print("\nEvaluation complete! Results saved to:", results_dir)
            
        except Exception as e:
            print(f"\nWarning: Evaluation failed with error: {e}")
            print("You can run evaluation manually with:")
            print(f"  python experiments/comprehensive_evaluate.py --checkpoint {checkpoint_dir / 'best_model.pth'}")


if __name__ == '__main__':
    main()

