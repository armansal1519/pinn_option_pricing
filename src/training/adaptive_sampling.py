"""
Adaptive sampling strategies for PINN training.
Implements residual-based adaptive sampling to focus on high-error regions.
Reference: arXiv:2207.04084
"""

import torch
import numpy as np
from typing import Tuple, Optional
from pathlib import Path


class ResidualBasedAdaptiveSampling:
    """
    Residual-based adaptive sampling for collocation points.
    
    Focuses sampling on regions with high PDE residual, improving
    training efficiency and accuracy.
    """
    
    def __init__(
        self,
        initial_num_points: int = 10000,
        adaptive_frequency: int = 1000,
        refinement_ratio: float = 0.3,
        error_threshold_percentile: float = 0.9
    ):
        """
        Initialize adaptive sampling.
        
        Args:
            initial_num_points: Initial number of collocation points
            adaptive_frequency: Frequency of resampling (in epochs)
            refinement_ratio: Fraction of points to replace with high-error points
            error_threshold_percentile: Percentile threshold for high-error points
        """
        self.initial_num_points = initial_num_points
        self.adaptive_frequency = adaptive_frequency
        self.refinement_ratio = refinement_ratio
        self.error_threshold_percentile = error_threshold_percentile
        
        self.current_points = None
        self.residual_history = []
        self.epoch_count = 0
    
    def initialize_points(
        self,
        S_min: float,
        S_max: float,
        t_min: float,
        t_max: float,
        num_assets: int,
        seed: Optional[int] = None
    ) -> torch.Tensor:
        """
        Initialize collocation points uniformly.
        
        Args:
            S_min: Minimum asset price
            S_max: Maximum asset price
            t_min: Minimum time
            t_max: Maximum time
            num_assets: Number of assets
            seed: Random seed
        
        Returns:
            Tensor of collocation points (N, num_assets + 1)
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Generate uniform random points
        S_points = np.random.uniform(
            S_min, S_max, 
            size=(self.initial_num_points, num_assets)
        )
        t_points = np.random.uniform(
            t_min, t_max,
            size=(self.initial_num_points, 1)
        )
        
        # Combine
        points = np.concatenate([S_points, t_points], axis=1)
        self.current_points = torch.FloatTensor(points)
        
        return self.current_points
    
    def compute_residuals(
        self,
        model: torch.nn.Module,
        pde,
        preprocessor,
        device: str = 'cpu'
    ) -> torch.Tensor:
        """
        Compute PDE residuals for current points.
        
        Args:
            model: PINN model
            pde: PDE object
            preprocessor: Data preprocessor
            device: Device to compute on
        
        Returns:
            Tensor of residuals (N,)
        """
        if self.current_points is None:
            raise ValueError("Points not initialized. Call initialize_points first.")
        
        model.eval()
        points = self.current_points.to(device)
        points.requires_grad_(True)
        
        # Split into S and t
        num_assets = points.shape[1] - 1
        S = points[:, :num_assets]
        t = points[:, num_assets:]
        
        # Denormalize for PDE computation
        S_denorm = preprocessor.denormalize_S(S.cpu().numpy())
        S_denorm = torch.FloatTensor(S_denorm).to(device)
        
        # Forward pass
        V = model(points)
        
        # Compute residual
        with torch.no_grad():
            residual = pde.compute_residual_efficient(
                V, S, t, model, S_denorm
            )
            residual = torch.abs(residual)
        
        return residual.cpu()
    
    def adapt_points(
        self,
        residuals: torch.Tensor,
        S_min: float,
        S_max: float,
        t_min: float,
        t_max: float,
        num_assets: int,
        seed: Optional[int] = None
    ) -> torch.Tensor:
        """
        Adapt collocation points based on residuals.
        
        Replaces low-error points with new points sampled near high-error regions.
        
        Args:
            residuals: PDE residuals for current points
            S_min: Minimum asset price
            S_max: Maximum asset price
            t_min: Minimum time
            t_max: Maximum time
            num_assets: Number of assets
            seed: Random seed
        
        Returns:
            Updated collocation points
        """
        if seed is not None:
            np.random.seed(seed)
        
        residuals_np = residuals.numpy().flatten()
        
        # Find high-error points
        threshold = np.percentile(residuals_np, self.error_threshold_percentile * 100)
        high_error_mask = residuals_np >= threshold
        
        # Number of points to replace
        num_replace = int(self.refinement_ratio * len(self.current_points))
        
        # Get indices of low-error points (to be replaced)
        low_error_indices = np.argsort(residuals_np)[:num_replace]
        
        # Get high-error points (to use as centers for new sampling)
        high_error_points = self.current_points[high_error_mask].cpu().numpy()
        
        if len(high_error_points) > 0:
            # Sample new points near high-error regions
            new_points = []
            for _ in range(num_replace):
                # Randomly select a high-error point as center
                center_idx = np.random.randint(len(high_error_points))
                center = high_error_points[center_idx]
                
                # Sample around center with Gaussian noise
                # Scale noise based on domain size
                S_scale = (S_max - S_min) * 0.1
                t_scale = (t_max - t_min) * 0.1
                
                noise = np.random.normal(0, 1, size=center.shape)
                noise[:num_assets] *= S_scale
                noise[num_assets:] *= t_scale
                
                new_point = center + noise
                
                # Clip to domain bounds
                new_point[:num_assets] = np.clip(new_point[:num_assets], S_min, S_max)
                new_point[num_assets:] = np.clip(new_point[num_assets:], t_min, t_max)
                
                new_points.append(new_point)
            
            new_points = np.array(new_points)
            
            # Replace low-error points
            updated_points = self.current_points.cpu().numpy().copy()
            updated_points[low_error_indices] = new_points
            self.current_points = torch.FloatTensor(updated_points)
        else:
            # If no high-error points, just resample uniformly
            S_points = np.random.uniform(
                S_min, S_max,
                size=(num_replace, num_assets)
            )
            t_points = np.random.uniform(
                t_min, t_max,
                size=(num_replace, 1)
            )
            new_points = np.concatenate([S_points, t_points], axis=1)
            
            updated_points = self.current_points.cpu().numpy().copy()
            updated_points[low_error_indices] = new_points
            self.current_points = torch.FloatTensor(updated_points)
        
        return self.current_points
    
    def should_adapt(self, epoch: int) -> bool:
        """Check if points should be adapted at this epoch."""
        return epoch > 0 and epoch % self.adaptive_frequency == 0
    
    def get_points(self) -> torch.Tensor:
        """Get current collocation points."""
        return self.current_points


class ImportanceSampling:
    """
    Importance sampling based on residual magnitude.
    Samples more frequently from high-residual regions.
    """
    
    def __init__(self, temperature: float = 1.0):
        """
        Initialize importance sampling.
        
        Args:
            temperature: Temperature parameter for softmax (higher = more uniform)
        """
        self.temperature = temperature
    
    def compute_weights(self, residuals: torch.Tensor) -> torch.Tensor:
        """
        Compute sampling weights from residuals.
        
        Args:
            residuals: PDE residuals
        
        Returns:
            Sampling weights (normalized probabilities)
        """
        # Convert residuals to probabilities using softmax
        # Higher residual -> higher probability
        weights = torch.softmax(residuals / self.temperature, dim=0)
        return weights
    
    def sample_indices(
        self,
        weights: torch.Tensor,
        num_samples: int,
        replace: bool = True
    ) -> torch.Tensor:
        """
        Sample indices according to weights.
        
        Args:
            weights: Sampling weights
            num_samples: Number of samples to draw
            replace: Whether to sample with replacement
        
        Returns:
            Indices of sampled points
        """
        probs = weights.numpy()
        indices = np.random.choice(
            len(probs),
            size=num_samples,
            replace=replace,
            p=probs
        )
        return torch.LongTensor(indices)

