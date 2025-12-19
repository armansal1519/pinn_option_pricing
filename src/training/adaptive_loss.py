"""
Adaptive Loss Weighting for PINN Training.

Dynamically adjusts loss weights to balance different components and improve convergence.
"""

import torch
import numpy as np
from typing import Dict, Optional
from collections import deque


class AdaptiveLossWeighting:
    """
    Adaptive loss weighting scheme.
    
    Dynamically adjusts weights based on:
    1. Relative loss magnitudes
    2. Gradient magnitudes
    3. Training progress
    """
    
    def __init__(
        self,
        initial_lambda_pde: float = 1.0,
        initial_lambda_bc: float = 10.0,
        update_frequency: int = 100,
        moving_average_window: int = 500,
        min_weight: float = 0.1,  # Increased minimum
        max_weight: float = 100.0,  # Reduced maximum
        method: str = "relative_magnitude"
    ):
        """
        Initialize adaptive loss weighting.
        
        Args:
            initial_lambda_pde: Initial PDE loss weight
            initial_lambda_bc: Initial boundary condition loss weight
            update_frequency: How often to update weights (in epochs)
            moving_average_window: Window size for moving average
            min_weight: Minimum allowed weight
            max_weight: Maximum allowed weight
            method: Weighting method ('relative_magnitude', 'gradient_norm', 'ntk')
        """
        self.lambda_pde = initial_lambda_pde
        self.lambda_bc = initial_lambda_bc
        
        self.initial_lambda_pde = initial_lambda_pde
        self.initial_lambda_bc = initial_lambda_bc
        
        self.update_frequency = update_frequency
        self.moving_average_window = moving_average_window
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.method = method
        
        # Prevent extreme weight ratios
        self.max_weight_ratio = 10.0  # Maximum ratio between weights
        
        # History for moving averages
        self.pde_loss_history = deque(maxlen=moving_average_window)
        self.bc_loss_history = deque(maxlen=moving_average_window)
        
        self.update_counter = 0
    
    def update(self, pde_loss: float, bc_loss: float, epoch: int) -> Dict[str, float]:
        """
        Update loss weights adaptively.
        
        Args:
            pde_loss: Current PDE loss
            bc_loss: Current boundary condition loss
            epoch: Current epoch
        
        Returns:
            Dictionary with updated weights
        """
        # Store losses
        self.pde_loss_history.append(pde_loss)
        self.bc_loss_history.append(bc_loss)
        self.update_counter += 1
        
        # Update weights periodically
        if self.update_counter >= self.update_frequency and len(self.pde_loss_history) >= 10:
            if self.method == "relative_magnitude":
                self._update_relative_magnitude()
            elif self.method == "gradient_norm":
                # Would need gradient information - skip for now
                pass
            elif self.method == "ntk":
                # NTK-based weighting - complex, skip for now
                pass
            
            self.update_counter = 0
        
        return {
            'lambda_pde': self.lambda_pde,
            'lambda_bc': self.lambda_bc
        }
    
    def _update_relative_magnitude(self):
        """Update weights based on relative loss magnitudes."""
        if len(self.pde_loss_history) < 10:
            return
        
        # Compute recent averages
        avg_pde = np.mean(list(self.pde_loss_history)[-100:])
        avg_bc = np.mean(list(self.bc_loss_history)[-100:])
        
        # Avoid division by zero
        if avg_pde < 1e-8 or avg_bc < 1e-8:
            return
        
        # Ratio of losses
        ratio = avg_pde / avg_bc
        
        # Adjust weights to balance: lambda_pde * L_pde ≈ lambda_bc * L_bc
        # Target: lambda_pde * avg_pde = lambda_bc * avg_bc
        # So: lambda_pde / lambda_bc = avg_bc / avg_pde
        
        # Compute new ratio
        target_ratio = avg_bc / avg_pde
        
        # Update weights while maintaining relative scale
        scale_factor = np.sqrt(target_ratio / (self.lambda_pde / (self.lambda_bc + 1e-8)))
        
        new_lambda_pde = self.lambda_pde * scale_factor
        new_lambda_bc = self.lambda_bc / scale_factor
        
        # Clip to valid range, but prevent extreme ratios
        # Limit the ratio between weights to prevent one from dominating
        max_ratio = 10.0  # Maximum ratio between weights
        new_lambda_pde = np.clip(new_lambda_pde, self.min_weight, self.max_weight)
        new_lambda_bc = np.clip(new_lambda_bc, self.min_weight, self.max_weight)
        
        # Ensure weights don't diverge too much
        if new_lambda_pde / (new_lambda_bc + 1e-8) > max_ratio:
            new_lambda_pde = new_lambda_bc * max_ratio
        elif new_lambda_bc / (new_lambda_pde + 1e-8) > max_ratio:
            new_lambda_bc = new_lambda_pde * max_ratio
        
        self.lambda_pde = np.clip(new_lambda_pde, self.min_weight, self.max_weight)
        self.lambda_bc = np.clip(new_lambda_bc, self.min_weight, self.max_weight)
    
    def get_weights(self) -> Dict[str, float]:
        """Get current loss weights."""
        return {
            'lambda_pde': self.lambda_pde,
            'lambda_bc': self.lambda_bc
        }


class CurriculumLossWeighting:
    """
    Curriculum-based loss weighting.
    
    Gradually transitions from emphasizing boundary conditions to full PDE solution.
    """
    
    def __init__(
        self,
        initial_lambda_pde: float = 0.1,
        final_lambda_pde: float = 1.0,
        initial_lambda_bc: float = 100.0,
        final_lambda_bc: float = 10.0,
        transition_epochs: int = 20000,
        start_epoch: int = 0
    ):
        """
        Initialize curriculum loss weighting.
        
        Args:
            initial_lambda_pde: Initial PDE weight (low to focus on BC first)
            final_lambda_pde: Final PDE weight
            initial_lambda_bc: Initial BC weight (high to enforce BCs)
            final_lambda_bc: Final BC weight
            transition_epochs: Epochs to transition over
            start_epoch: Starting epoch
        """
        self.initial_lambda_pde = initial_lambda_pde
        self.final_lambda_pde = final_lambda_pde
        self.initial_lambda_bc = initial_lambda_bc
        self.final_lambda_bc = final_lambda_bc
        self.transition_epochs = transition_epochs
        self.start_epoch = start_epoch
    
    def get_weights(self, epoch: int) -> Dict[str, float]:
        """
        Get weights for current epoch.
        
        Args:
            epoch: Current epoch
        
        Returns:
            Dictionary with weights
        """
        # Compute progress (0 to 1)
        progress = min(1.0, max(0.0, (epoch - self.start_epoch) / self.transition_epochs))
        
        # Linear interpolation
        lambda_pde = self.initial_lambda_pde + (self.final_lambda_pde - self.initial_lambda_pde) * progress
        lambda_bc = self.initial_lambda_bc + (self.final_lambda_bc - self.initial_lambda_bc) * progress
        
        return {
            'lambda_pde': lambda_pde,
            'lambda_bc': lambda_bc
        }

