"""
Automated hyperparameter tuning for PINN model.
Uses grid search or Bayesian optimization to find optimal hyperparameters.
"""

import argparse
import sys
from pathlib import Path
import torch
import numpy as np
import json
from typing import Dict, List, Tuple
import itertools

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from main import setup_device, load_data, setup_pde, setup_boundary_conditions, setup_preprocessor, setup_model, setup_loss, setup_trainer


def grid_search_hyperparameters(
    base_config: Dict,
    param_grid: Dict[str, List],
    num_epochs: int = 10000,
    validation_freq: int = 1000,
    device: str = "cpu"
) -> List[Dict]:
    """
    Perform grid search over hyperparameter space.
    
    Args:
        base_config: Base configuration dictionary
        param_grid: Dictionary of parameter names to lists of values to try
        num_epochs: Number of training epochs per configuration
        validation_freq: Frequency of validation evaluation
        device: Device for training
    
    Returns:
        List of results dictionaries with hyperparameters and validation loss
    """
    results = []
    
    # Generate all combinations
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    combinations = list(itertools.product(*param_values))
    
    print(f"Grid search: {len(combinations)} configurations to test")
    print(f"Parameters: {param_names}")
    
    for idx, combination in enumerate(combinations):
        print(f"\n{'='*80}")
        print(f"Configuration {idx+1}/{len(combinations)}")
        print(f"{'='*80}")
        
        # Create config with this combination
        config = base_config.copy()
        for name, value in zip(param_names, combination):
            # Navigate nested config structure
            if name.startswith('training.'):
                key = name.split('.')[1]
                config['training'][key] = value
            elif name.startswith('model.'):
                key = name.split('.')[1]
                config['model'][key] = value
            elif name.startswith('loss_weights.'):
                key = name.split('.')[1]
                config['training']['loss_weights'][key] = value
            else:
                config[name] = value
        
        print(f"Parameters: {dict(zip(param_names, combination))}")
        
        try:
            # Setup and train
            device_obj = setup_device(config)
            S0, volatilities, r, correlation_matrix = load_data(config)
            pde = setup_pde(config, volatilities, r, correlation_matrix, device_obj)
            boundary_conditions = setup_boundary_conditions(config, len(S0))
            preprocessor = setup_preprocessor(config)
            model = setup_model(config, len(S0), boundary_conditions)
            loss_fn = setup_loss(config)
            trainer = setup_trainer(config, model, pde, boundary_conditions, preprocessor, loss_fn, device_obj)
            
            # Train for limited epochs
            history = trainer.train(
                num_epochs=num_epochs,
                num_interior=config['collocation']['num_interior'],
                num_boundary=config['collocation']['num_boundary'],
                batch_size_pde=config['training'].get('batch_size_pde', 10000),
                batch_size_bc=config['training'].get('batch_size_bc', 1000),
                early_stopping=False,
                verbose=False,
                validation_freq=validation_freq,
                num_validation_points=500,
                config=config,
                seed=config.get('random_seed', 42)
            )
            
            # Get best validation loss
            best_val_loss = float('inf')
            if 'validation_pde_loss' in history:
                val_losses = history['validation_pde_loss']
                if len(val_losses) > 0:
                    best_val_loss = min(val_losses)
            
            # Get final training loss as fallback
            if best_val_loss == float('inf') and len(history['total_loss']) > 0:
                best_val_loss = min(history['total_loss'][-100:])  # Last 100 epochs
            
            result = {
                'config_id': idx,
                'hyperparameters': dict(zip(param_names, combination)),
                'best_validation_loss': best_val_loss,
                'final_training_loss': history['total_loss'][-1] if len(history['total_loss']) > 0 else float('inf'),
                'best_pde_loss': min(history['pde_loss']) if len(history['pde_loss']) > 0 else float('inf'),
                'best_bc_loss': min(history['bc_loss']) if len(history['bc_loss']) > 0 else float('inf'),
            }
            results.append(result)
            
            print(f"Best validation loss: {best_val_loss:.6f}")
            
        except Exception as e:
            print(f"ERROR in configuration {idx+1}: {e}")
            result = {
                'config_id': idx,
                'hyperparameters': dict(zip(param_names, combination)),
                'error': str(e)
            }
            results.append(result)
    
    return results


def find_best_configuration(results: List[Dict]) -> Dict:
    """Find best configuration from grid search results."""
    valid_results = [r for r in results if 'best_validation_loss' in r and r['best_validation_loss'] != float('inf')]
    
    if len(valid_results) == 0:
        print("No valid results found!")
        return None
    
    best = min(valid_results, key=lambda x: x['best_validation_loss'])
    return best


def main():
    parser = argparse.ArgumentParser(description='Hyperparameter tuning for PINN')
    parser.add_argument('--config', type=str, default='src/config/config.yaml',
                       help='Path to base config file')
    parser.add_argument('--num-epochs', type=int, default=10000,
                       help='Number of epochs per configuration')
    parser.add_argument('--output', type=str, default='results/hyperparameter_tuning.json',
                       help='Output file for results')
    args = parser.parse_args()
    
    # Load base config
    config = load_config(args.config)
    
    # Define parameter grid
    param_grid = {
        'training.learning_rate': [0.0001, 0.0005, 0.001],
        'loss_weights.lambda_pde': [1.0, 5.0, 10.0, 20.0],
        'loss_weights.lambda_bc': [10.0, 50.0, 100.0, 500.0],
    }
    
    # Optional: add more parameters
    # param_grid['model.hidden_layers'] = [
    #     [128, 128, 64],
    #     [128, 128, 128, 64],
    #     [256, 256, 128]
    # ]
    
    print("="*80)
    print("HYPERPARAMETER TUNING")
    print("="*80)
    print(f"\nParameter grid: {param_grid}")
    print(f"Total configurations: {np.prod([len(v) for v in param_grid.values()])}")
    
    # Perform grid search
    device = setup_device(config)
    results = grid_search_hyperparameters(
        config,
        param_grid,
        num_epochs=args.num_epochs,
        validation_freq=1000,
        device=str(device)
    )
    
    # Find best configuration
    best = find_best_configuration(results)
    
    if best:
        print("\n" + "="*80)
        print("BEST CONFIGURATION")
        print("="*80)
        print(f"Config ID: {best['config_id']}")
        print(f"Hyperparameters:")
        for key, value in best['hyperparameters'].items():
            print(f"  {key}: {value}")
        print(f"Best validation loss: {best['best_validation_loss']:.6f}")
        print(f"Best PDE loss: {best['best_pde_loss']:.6f}")
        print(f"Best BC loss: {best['best_bc_loss']:.6f}")
    
    # Save results
    output_file = Path(args.output)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump({
            'results': results,
            'best_configuration': best,
            'param_grid': param_grid
        }, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")


if __name__ == '__main__':
    main()

