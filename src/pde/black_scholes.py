"""
Multi-dimensional Black-Scholes PDE formulation for PINN.
"""

import torch
import numpy as np
from typing import Optional, Union


class BlackScholesPDE:
    """Multi-dimensional Black-Scholes PDE for N assets."""
    
    def __init__(
        self,
        r: Union[float, torch.Tensor],
        sigma: Union[float, np.ndarray, torch.Tensor],
        correlation_matrix: Optional[Union[np.ndarray, torch.Tensor]] = None,
        num_assets: Optional[int] = None,
        device: str = "cpu"
    ):
        """
        Initialize multi-dimensional Black-Scholes PDE.
        
        Args:
            r: Risk-free rate (scalar or tensor)
            sigma: Volatilities (scalar, array of shape (num_assets,), or tensor)
            correlation_matrix: Correlation matrix of shape (num_assets, num_assets)
                               If None, assumes independent assets (identity matrix)
            num_assets: Number of assets (required if sigma is scalar and correlation_matrix is None)
            device: Device for tensor operations
        """
        self.device = device
        
        # Convert r to tensor
        if isinstance(r, (int, float)):
            self.r = torch.tensor(r, dtype=torch.float32, device=device)
        else:
            self.r = r.to(device) if isinstance(r, torch.Tensor) else torch.tensor(r, dtype=torch.float32, device=device)
        
        # Convert sigma to tensor
        if isinstance(sigma, (int, float)):
            if num_assets is None:
                raise ValueError("num_assets must be provided if sigma is scalar")
            self.sigma = torch.full((num_assets,), sigma, dtype=torch.float32, device=device)
        elif isinstance(sigma, np.ndarray):
            self.sigma = torch.from_numpy(sigma).float().to(device)
        else:
            self.sigma = sigma.to(device) if isinstance(sigma, torch.Tensor) else torch.tensor(sigma, dtype=torch.float32, device=device)
        
        self.num_assets = len(self.sigma)
        
        # Set up correlation matrix
        if correlation_matrix is None:
            self.correlation_matrix = torch.eye(self.num_assets, device=device)
        elif isinstance(correlation_matrix, np.ndarray):
            self.correlation_matrix = torch.from_numpy(correlation_matrix).float().to(device)
        else:
            self.correlation_matrix = correlation_matrix.to(device) if isinstance(correlation_matrix, torch.Tensor) else torch.tensor(correlation_matrix, dtype=torch.float32, device=device)
        
        # Validate shapes
        if self.correlation_matrix.shape != (self.num_assets, self.num_assets):
            raise ValueError(f"Correlation matrix must be {self.num_assets}x{self.num_assets}")
        
        if len(self.sigma) != self.num_assets:
            raise ValueError(f"Sigma must have length {self.num_assets}")
    
    def compute_residual(
        self,
        V: torch.Tensor,
        S: torch.Tensor,
        t: torch.Tensor,
        model: torch.nn.Module
    ) -> torch.Tensor:
        """
        Compute PDE residual for multi-dimensional Black-Scholes equation.
        
        The multi-dimensional Black-Scholes PDE is:
        ∂V/∂t + Σᵢ r·Sᵢ·(∂V/∂Sᵢ) + (1/2)·Σᵢ,ⱼ ρᵢⱼ·σᵢ·σⱼ·Sᵢ·Sⱼ·(∂²V/∂Sᵢ∂Sⱼ) - r·V = 0
        
        Args:
            V: Option values from model (batch_size, 1)
            S: Asset prices (batch_size, num_assets) - normalized
            t: Time values (batch_size, 1) - normalized
            model: PINN model (for computing gradients)
        
        Returns:
            PDE residual (batch_size,)
        """
        batch_size = S.shape[0]
        
        # Enable gradient computation
        S.requires_grad_(True)
        t.requires_grad_(True)
        
        # Get input tensor (concatenate S and t)
        inputs = torch.cat([S, t], dim=1)
        
        # Forward pass to get V
        V = model(inputs)
        
        # Compute ∂V/∂t
        dV_dt = torch.autograd.grad(
            outputs=V,
            inputs=t,
            grad_outputs=torch.ones_like(V),
            create_graph=True,
            retain_graph=True
        )[0]
        
        # Compute ∂V/∂Sᵢ for each asset
        dV_dS = []
        for i in range(self.num_assets):
            dV_dSi = torch.autograd.grad(
                outputs=V,
                inputs=S,
                grad_outputs=torch.ones_like(V),
                create_graph=True,
                retain_graph=True,
                only_inputs=True
            )[0][:, i:i+1]
            dV_dS.append(dV_dSi)
        
        dV_dS = torch.cat(dV_dS, dim=1)  # (batch_size, num_assets)
        
        # Compute ∂²V/∂Sᵢ∂Sⱼ for cross terms
        d2V_dS2 = torch.zeros(batch_size, self.num_assets, self.num_assets, device=self.device)
        for i in range(self.num_assets):
            for j in range(self.num_assets):
                d2V_dSidSj = torch.autograd.grad(
                    outputs=dV_dS[:, i],
                    inputs=S,
                    grad_outputs=torch.ones(batch_size, device=self.device),
                    create_graph=True,
                    retain_graph=True,
                    only_inputs=True
                )[0][:, j]
                d2V_dS2[:, i, j] = d2V_dSidSj
        
        # Note: We need to denormalize S for the PDE computation
        # Assuming S is normalized to [0, 1], we need the actual S values
        # For now, we'll work with normalized values and scale appropriately
        # This is a simplification - in practice, you'd want proper denormalization
        
        # Compute PDE residual
        # Term 1: ∂V/∂t
        residual = dV_dt.squeeze()
        
        # Term 2: Σᵢ r·Sᵢ·(∂V/∂Sᵢ)
        for i in range(self.num_assets):
            residual = residual + self.r * S[:, i] * dV_dS[:, i]
        
        # Term 3: (1/2)·Σᵢ,ⱼ ρᵢⱼ·σᵢ·σⱼ·Sᵢ·Sⱼ·(∂²V/∂Sᵢ∂Sⱼ)
        for i in range(self.num_assets):
            for j in range(self.num_assets):
                cross_term = 0.5 * self.correlation_matrix[i, j] * self.sigma[i] * self.sigma[j] * S[:, i] * S[:, j] * d2V_dS2[:, i, j]
                residual = residual + cross_term
        
        # Term 4: -r·V
        residual = residual - self.r * V.squeeze()
        
        return residual
    
    def compute_residual_efficient(
        self,
        V: torch.Tensor,
        S: torch.Tensor,
        t: torch.Tensor,
        model: torch.nn.Module,
        S_denorm: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute PDE residual using more efficient gradient computation.
        
        This version uses S_denorm (denormalized asset prices) for proper PDE computation.
        
        Args:
            V: Option values from model (batch_size, 1)
            S: Asset prices (batch_size, num_assets) - normalized input
            t: Time values (batch_size, 1) - normalized input
            model: PINN model
            S_denorm: Denormalized asset prices (batch_size, num_assets) - actual prices
        
        Returns:
            PDE residual (batch_size,)
        """
        if S_denorm is None:
            S_denorm = S  # Fallback to normalized if not provided
        
        batch_size = S.shape[0]
        
        # Enable gradient computation
        S.requires_grad_(True)
        t.requires_grad_(True)
        
        # Get input tensor
        inputs = torch.cat([S, t], dim=1)
        
        # Forward pass
        V = model(inputs)
        
        # Compute gradients more efficiently using torch.autograd.grad with multiple outputs
        # Compute all first-order derivatives at once
        gradients_S = torch.autograd.grad(
            outputs=V.sum(),
            inputs=S,
            create_graph=True,
            retain_graph=True
        )[0]  # (batch_size, num_assets)
        
        gradient_t = torch.autograd.grad(
            outputs=V.sum(),
            inputs=t,
            create_graph=True,
            retain_graph=True
        )[0]  # (batch_size, 1)
        
        # Compute second-order derivatives (Hessian diagonal and off-diagonal)
        d2V_dS2 = torch.zeros(batch_size, self.num_assets, self.num_assets, device=self.device)
        
        for i in range(self.num_assets):
            # Diagonal terms
            d2V_dSi2 = torch.autograd.grad(
                outputs=gradients_S[:, i].sum(),
                inputs=S,
                create_graph=True,
                retain_graph=True,
                only_inputs=True
            )[0][:, i]
            d2V_dS2[:, i, i] = d2V_dSi2
            
            # Off-diagonal terms
            for j in range(i + 1, self.num_assets):
                d2V_dSidSj = torch.autograd.grad(
                    outputs=gradients_S[:, i].sum(),
                    inputs=S,
                    create_graph=True,
                    retain_graph=True,
                    only_inputs=True
                )[0][:, j]
                d2V_dS2[:, i, j] = d2V_dSidSj
                d2V_dS2[:, j, i] = d2V_dSidSj  # Symmetry
        
        # Compute PDE residual using denormalized prices
        # Term 1: ∂V/∂t
        residual = gradient_t.squeeze()
        
        # Term 2: Σᵢ r·Sᵢ·(∂V/∂Sᵢ)
        for i in range(self.num_assets):
            residual = residual + self.r * S_denorm[:, i] * gradients_S[:, i]
        
        # Term 3: (1/2)·Σᵢ,ⱼ ρᵢⱼ·σᵢ·σⱼ·Sᵢ·Sⱼ·(∂²V/∂Sᵢ∂Sⱼ)
        for i in range(self.num_assets):
            for j in range(self.num_assets):
                cross_term = 0.5 * self.correlation_matrix[i, j] * self.sigma[i] * self.sigma[j] * S_denorm[:, i] * S_denorm[:, j] * d2V_dS2[:, i, j]
                residual = residual + cross_term
        
        # Term 4: -r·V
        residual = residual - self.r * V.squeeze()
        
        return residual
    
    def compute_residual_lightweight(
        self,
        V: torch.Tensor,
        S: torch.Tensor,
        t: torch.Tensor,
        S_denorm: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute approximate PDE residual using only first-order derivatives.
        This is a memory-efficient version for adaptive sampling that avoids
        computing expensive second-order derivatives (Hessian).
        
        Uses simplified approximation for second derivatives to save memory.
        
        Args:
            V: Option values from model (batch_size, 1)
            S: Asset prices (batch_size, num_assets) - with gradients
            t: Time values (batch_size, 1) - with gradients
            S_denorm: Denormalized asset prices (batch_size, num_assets)
        
        Returns:
            Approximate PDE residual (batch_size,)
        """
        if S_denorm is None:
            S_denorm = S
        
        # Compute first-order derivatives (no create_graph to save memory)
        gradients_S = torch.autograd.grad(
            outputs=V.sum(),
            inputs=S,
            create_graph=False,  # Don't need second-order gradients
            retain_graph=False
        )[0]  # (batch_size, num_assets)
        
        gradient_t = torch.autograd.grad(
            outputs=V.sum(),
            inputs=t,
            create_graph=False,
            retain_graph=False
        )[0]  # (batch_size, 1)
        
        # Simplified PDE residual (focusing on main terms, approximating second derivatives)
        # Term 1: ∂V/∂t
        term1 = gradient_t.squeeze()
        
        # Term 2: r * Σ S_i * ∂V/∂S_i
        term2 = self.r * torch.sum(S_denorm * gradients_S, dim=1)
        
        # Term 3: Simplified second derivative term
        # Approximate: 0.5 * Σ σ_i² * S_i² * (∂V/∂S_i) / S_i ≈ 0.5 * Σ σ_i² * S_i * ∂V/∂S_i
        # This is a rough approximation but sufficient for adaptive sampling
        term3 = 0.5 * torch.sum(
            (self.sigma ** 2).unsqueeze(0) * S_denorm * gradients_S,
            dim=1
        )
        
        # Term 4: -r * V
        term4 = -self.r * V.squeeze()
        
        # Residual: ∂V/∂t + r*ΣS_i*∂V/∂S_i + 0.5*Σσ_i²*S_i*∂V/∂S_i - r*V
        # Note: This is an approximation, but sufficient for identifying high-error regions
        residual = term1 + term2 + term3 + term4
        
        return residual




