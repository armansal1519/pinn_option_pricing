"""
Simple evaluation focusing on boundary conditions and basic predictions.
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


def main():
    config = load_config('src/config/config.yaml')
    device = torch.device('cuda' if (torch.cuda.is_available() and config.get('device') == 'cuda') else 'cpu')
    
    checkpoint_path = Path('checkpoints/best_model.pth')
    if not checkpoint_path.exists():
        print("ERROR: No trained model found.")
        return
    
    print("Loading model...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model_config = config['model']
    num_assets = config['data']['num_assets']
    
    model = PINN(
        input_dim=num_assets + 1,
        hidden_layers=model_config['hidden_layers'],
        activation=model_config['activation']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded (epoch {checkpoint.get('epoch', 'unknown')}, loss: {checkpoint.get('best_loss', 'unknown'):.2f})\n")
    
    preprocessor = DataPreprocessor(
        S_min=0.0, S_max=200.0, t_min=0.0, t_max=1.0, normalize_inputs=True
    )
    
    option_config = config['option']
    K = option_config['strike']
    T = option_config['maturity']
    
    boundary_conditions = BoundaryConditions(
        option_type=option_config['type'],
        payoff_type=option_config['payoff_type'],
        strike=K,
        maturity=T,
        num_assets=num_assets,
        rainbow_type=option_config.get('rainbow_type'),
        device=str(device)
    )
    
    print("="*60)
    print("BOUNDARY CONDITION EVALUATION (at expiry t=T)")
    print("="*60)
    
    # Test cases at expiry
    test_cases = [
        ([190.0, 140.0], "In-the-money"),
        ([100.0, 100.0], "At-the-money"),
        ([80.0, 80.0], "Out-of-the-money"),
        ([150.0, 150.0], "Deep in-the-money"),
        ([50.0, 50.0], "Deep out-of-the-money"),
    ]
    
    predictions = []
    actuals = []
    
    for S_vals, desc in test_cases:
        S = torch.tensor([S_vals], dtype=torch.float32).to(device)
        
        # Actual payoff
        actual_payoff = boundary_conditions.payoff_at_expiry(S).item()
        
        # PINN prediction
        inputs = preprocessor.prepare_inputs(S.cpu().numpy(), np.array([T]))
        with torch.no_grad():
            predicted = model(inputs.to(device)).item()
        
        error = abs(predicted - actual_payoff)
        rel_error = error / (actual_payoff + 1e-8) * 100
        
        predictions.append(predicted)
        actuals.append(actual_payoff)
        
        print(f"\n{desc}:")
        print(f"  S = {S_vals}")
        print(f"  Actual payoff: {actual_payoff:.4f}")
        print(f"  PINN prediction: {predicted:.4f}")
        print(f"  Absolute error: {error:.4f}")
        print(f"  Relative error: {rel_error:.2f}%")
    
    # Summary statistics
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    
    mae = np.mean(np.abs(predictions - actuals))
    rmse = np.sqrt(np.mean((predictions - actuals)**2))
    
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"Mean Relative Error: {np.mean(np.abs((predictions - actuals) / (actuals + 1e-8))) * 100:.2f}%")
    
    print("\n" + "="*60)
    print("NOTE: For production use, compare with Monte Carlo benchmark")
    print("Run: python experiments/compare_methods.py --checkpoint checkpoints/best_model.pth")
    print("="*60)


if __name__ == '__main__':
    main()




