"""
Loss functions for PINN training.
"""

import torch
import torch.nn as nn
from typing import Optional


class PINNLoss(nn.Module):
    """Physics-Informed Neural Network loss function."""
    
    def __init__(
        self,
        lambda_pde: float = 1.0,
        lambda_bc: float = 10.0,
        normalize_losses: bool = True,
        use_gradient_enhanced: bool = False,
        lambda_grad: float = 0.1
    ):
        """
        Initialize PINN loss function.
        
        Args:
            lambda_pde: Weight for PDE residual loss
            lambda_bc: Weight for boundary condition loss
            normalize_losses: Whether to normalize losses by their initial magnitudes
            use_gradient_enhanced: Whether to use gradient-enhanced loss (gPINN)
            lambda_grad: Weight for gradient-enhanced loss
        """
        super(PINNLoss, self).__init__()
        self.lambda_pde = lambda_pde
        self.lambda_bc = lambda_bc
        self.normalize_losses = normalize_losses
        self.use_gradient_enhanced = use_gradient_enhanced
        self.lambda_grad = lambda_grad
        
        # Track initial loss magnitudes for normalization
        self.initial_pde_loss = None
        self.initial_bc_loss = None
        self.initial_grad_loss = None
        self.normalization_epochs = 100  # Use first N epochs to estimate normalization
        self.epoch_count = 0
    
    def pde_residual_loss(
        self,
        pde_residual: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute PDE residual loss.
        
        L_pde = (1/N_pde) Σᵢ [R(xᵢ, tᵢ)]²
        
        Args:
            pde_residual: PDE residuals (batch_size,)
        
        Returns:
            PDE loss (scalar)
        """
        return torch.mean(pde_residual ** 2)
    
    def boundary_condition_loss(
        self,
        predicted_values: torch.Tensor,
        target_values: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute boundary condition loss.
        
        L_bc = (1/N_bc) Σⱼ [V(xⱼ, tⱼ) - V_true(xⱼ, tⱼ)]²
        
        Args:
            predicted_values: Predicted option values (batch_size, 1) or (batch_size,)
            target_values: Target option values (batch_size, 1) or (batch_size,)
        
        Returns:
            Boundary condition loss (scalar)
        """
        if predicted_values.dim() > 1:
            predicted_values = predicted_values.squeeze()
        if target_values.dim() > 1:
            target_values = target_values.squeeze()
        
        return torch.mean((predicted_values - target_values) ** 2)
    
    def gradient_enhanced_loss(
        self,
        pde_residual: torch.Tensor,
        S: torch.Tensor,
        t: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute gradient-enhanced loss (gPINN).
        
        Adds gradient information of PDE residual to improve accuracy.
        
        Args:
            pde_residual: PDE residuals (batch_size,)
            S: Asset prices (batch_size, num_assets)
            t: Time values (batch_size, 1)
        
        Returns:
            Gradient-enhanced loss (scalar)
        """
        # Compute gradients of residual w.r.t. inputs
        grad_S = torch.autograd.grad(
            outputs=pde_residual.sum(),
            inputs=S,
            create_graph=True,
            retain_graph=True
        )[0]
        
        grad_t = torch.autograd.grad(
            outputs=pde_residual.sum(),
            inputs=t,
            create_graph=True,
            retain_graph=True
        )[0]
        
        # Gradient-enhanced loss: sum of squared gradients
        grad_loss = torch.mean(grad_S ** 2) + torch.mean(grad_t ** 2)
        return grad_loss
    
    def forward(
        self,
        pde_residual: Optional[torch.Tensor] = None,
        predicted_values: Optional[torch.Tensor] = None,
        target_values: Optional[torch.Tensor] = None,
        S: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None
    ) -> tuple:
        """
        Compute total PINN loss.
        
        L_total = λ_pde·L_pde + λ_bc·L_bc + λ_grad·L_grad (if gradient-enhanced)
        
        Args:
            pde_residual: PDE residuals (batch_size,)
            predicted_values: Predicted option values at boundary points
            target_values: Target option values at boundary points
            S: Asset prices (batch_size, num_assets) - required for gradient-enhanced loss
            t: Time values (batch_size, 1) - required for gradient-enhanced loss
        
        Returns:
            Tuple of (total_loss, pde_loss, bc_loss, grad_loss)
        """
        device = pde_residual.device if pde_residual is not None else 'cpu'
        pde_loss = torch.tensor(0.0, device=device)
        bc_loss = torch.tensor(0.0, device=device)
        grad_loss = torch.tensor(0.0, device=device)
        
        if pde_residual is not None:
            pde_loss = self.pde_residual_loss(pde_residual)
            
            # Gradient-enhanced loss (gPINN)
            if self.use_gradient_enhanced and S is not None and t is not None:
                grad_loss = self.gradient_enhanced_loss(pde_residual, S, t)
        
        if predicted_values is not None and target_values is not None:
            bc_loss = self.boundary_condition_loss(predicted_values, target_values)
        
        # Update normalization factors during initial epochs
        if self.normalize_losses and self.epoch_count < self.normalization_epochs:
            if self.initial_pde_loss is None and pde_loss.item() > 0:
                self.initial_pde_loss = pde_loss.item()
            if self.initial_bc_loss is None and bc_loss.item() > 0:
                self.initial_bc_loss = bc_loss.item()
            if self.use_gradient_enhanced and self.initial_grad_loss is None and grad_loss.item() > 0:
                self.initial_grad_loss = grad_loss.item()
            self.epoch_count += 1
        
        # Normalize losses by their initial magnitudes if enabled
        if self.normalize_losses:
            if self.initial_pde_loss is not None and self.initial_pde_loss > 1e-8:
                pde_loss = pde_loss / self.initial_pde_loss
            if self.initial_bc_loss is not None and self.initial_bc_loss > 1e-8:
                bc_loss = bc_loss / self.initial_bc_loss
            if self.use_gradient_enhanced and self.initial_grad_loss is not None and self.initial_grad_loss > 1e-8:
                grad_loss = grad_loss / self.initial_grad_loss
        
        # Compute total loss
        total_loss = self.lambda_pde * pde_loss + self.lambda_bc * bc_loss
        if self.use_gradient_enhanced:
            total_loss = total_loss + self.lambda_grad * grad_loss
        
        return total_loss, pde_loss, bc_loss, grad_loss




