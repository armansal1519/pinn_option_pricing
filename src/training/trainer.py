"""
PINN training loop and utilities.
"""

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR, ReduceLROnPlateau, LambdaLR
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, List
from tqdm import tqdm
import time
import logging
from datetime import datetime

from ..models.pinn import PINN
from ..pde.black_scholes import BlackScholesPDE
from ..pde.boundary_conditions import BoundaryConditions
from ..data.data_utils import DataPreprocessor
from .loss_functions import PINNLoss
from .adaptive_loss import AdaptiveLossWeighting, CurriculumLossWeighting
from .adaptive_sampling import ResidualBasedAdaptiveSampling


class PINNTrainer:
    """Trainer for Physics-Informed Neural Networks."""
    
    def __init__(
        self,
        model: PINN,
        pde: BlackScholesPDE,
        boundary_conditions: BoundaryConditions,
        preprocessor: DataPreprocessor,
        loss_fn: PINNLoss,
        optimizer: str = "adam",
        learning_rate: float = 0.001,
        lr_scheduler: Optional[str] = None,
        lr_decay_rate: float = 0.5,
        lr_decay_steps: int = 10000,
        device: str = "cpu",
        checkpoint_dir: Optional[Path] = None,
        log_dir: Optional[Path] = None,
        use_adaptive_loss: bool = False,
        use_gradient_clipping: bool = True,
        gradient_clip_value: float = 1.0,
        log_frequency: int = 100,
        use_adaptive_sampling: bool = False,
        adaptive_sampling_freq: int = 2000
    ):
        """
        Initialize PINN trainer.
        
        Args:
            model: PINN model
            pde: Black-Scholes PDE object
            boundary_conditions: Boundary conditions object
            preprocessor: Data preprocessor
            loss_fn: Loss function
            optimizer: Optimizer name ('adam' or 'lbfgs')
            learning_rate: Learning rate
            lr_scheduler: Learning rate scheduler ('step', 'cosine', 'plateau', or None)
            lr_decay_rate: Decay rate for step scheduler
            lr_decay_steps: Decay steps for step scheduler
            device: Device for computation
            checkpoint_dir: Directory to save checkpoints
            log_dir: Directory to save training logs
            use_adaptive_loss: Whether to use adaptive loss weighting
            use_gradient_clipping: Whether to clip gradients
            gradient_clip_value: Maximum gradient norm for clipping
            log_frequency: Frequency of detailed logging (in epochs)
        """
        self.model = model.to(device)
        self.pde = pde
        self.boundary_conditions = boundary_conditions
        self.preprocessor = preprocessor
        self.loss_fn = loss_fn
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.log_dir = Path(log_dir) if log_dir else None
        self.use_gradient_clipping = use_gradient_clipping
        self.gradient_clip_value = gradient_clip_value
        self.log_frequency = log_frequency
        
        # Setup logging
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log_file = self.log_dir / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
            logging.basicConfig(
                level=logging.INFO,
                format='%(asctime)s - %(levelname)s - %(message)s',
                handlers=[
                    logging.FileHandler(log_file),
                    logging.StreamHandler()
                ]
            )
            self.logger = logging.getLogger(__name__)
        else:
            self.logger = logging.getLogger(__name__)
            self.logger.setLevel(logging.INFO)
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
            self.logger.addHandler(handler)
        
        # Setup adaptive loss weighting
        self.use_adaptive_loss = use_adaptive_loss
        if use_adaptive_loss:
            self.adaptive_loss = AdaptiveLossWeighting(
                initial_lambda_pde=loss_fn.lambda_pde,
                initial_lambda_bc=loss_fn.lambda_bc
            )
        else:
            self.adaptive_loss = None
        
        # Setup optimizer
        if optimizer.lower() == "adam":
            self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        elif optimizer.lower() == "lbfgs":
            self.optimizer = optim.LBFGS(
                self.model.parameters(),
                lr=learning_rate,
                max_iter=20,
                max_eval=None,
                tolerance_grad=1e-07,
                tolerance_change=1e-09,
                history_size=100
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer}")
        
        self.optimizer_name = optimizer.lower()
        
        # Setup learning rate scheduler with warmup
        self.lr_scheduler = None
        self.warmup_epochs = 1000
        self.initial_lr = learning_rate
        self.target_lr = learning_rate
        
        if lr_scheduler == "step":
            self.lr_scheduler = StepLR(self.optimizer, step_size=lr_decay_steps, gamma=lr_decay_rate)
        elif lr_scheduler == "cosine":
            self.lr_scheduler = CosineAnnealingLR(self.optimizer, T_max=lr_decay_steps)
        elif lr_scheduler == "plateau":
            self.lr_scheduler = ReduceLROnPlateau(self.optimizer, mode='min', factor=lr_decay_rate, patience=lr_decay_steps//10)
        
        # Training history
        self.history = {
            'total_loss': [],
            'pde_loss': [],
            'bc_loss': [],
            'epoch': [],
            'learning_rate': [],
            'gradient_norm': [],
            'pde_residual_mean': [],
            'pde_residual_std': [],
            'bc_error_mean': [],
            'bc_error_std': [],
            'lambda_pde': [],
            'lambda_bc': []
        }
        
        # Early stopping
        self.best_loss = float('inf')
        self.patience_counter = 0
        self.best_epoch = 0
        
        # Adaptive sampling
        self.use_adaptive_sampling = use_adaptive_sampling
        self.adaptive_sampling_freq = adaptive_sampling_freq
        self.adaptive_sampler = None
    
    def train_step(
        self,
        interior_points: torch.Tensor,
        boundary_points: torch.Tensor,
        boundary_targets: torch.Tensor
    ) -> Dict[str, float]:
        """
        Perform one training step.
        
        Args:
            interior_points: Interior collocation points (batch_size, input_dim)
            boundary_points: Boundary collocation points (batch_size_bc, input_dim)
            boundary_targets: Target values at boundary points (batch_size_bc,)
        
        Returns:
            Dictionary with loss values
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        # Ensure inputs require gradients for PDE computation
        interior_points = interior_points.requires_grad_(True)
        boundary_points = boundary_points.requires_grad_(True)
        
        # Separate S and t from inputs
        num_assets = interior_points.shape[1] - 1
        S_interior = interior_points[:, :num_assets]
        t_interior = interior_points[:, num_assets:]
        
        S_boundary = boundary_points[:, :num_assets]
        t_boundary = boundary_points[:, num_assets:]
        
        # Denormalize for PDE computation (detached copy for actual values)
        S_interior_denorm = self.preprocessor.denormalize_S(S_interior.detach().cpu().numpy())
        S_interior_denorm = torch.FloatTensor(S_interior_denorm).to(self.device)
        
        # Forward pass for interior points
        V_interior = self.model(interior_points)
        
        # Compute PDE residual
        pde_residual = self.pde.compute_residual_efficient(
            V_interior, S_interior, t_interior, self.model, S_interior_denorm
        )
        
        # Forward pass for boundary points
        V_boundary = self.model(boundary_points)
        
        # Compute loss (with gradient-enhanced if enabled)
        loss_result = self.loss_fn(
            pde_residual=pde_residual,
            predicted_values=V_boundary,
            target_values=boundary_targets,
            S=S_interior if self.loss_fn.use_gradient_enhanced else None,
            t=t_interior if self.loss_fn.use_gradient_enhanced else None
        )
        
        # Handle both old and new loss return formats
        if len(loss_result) == 4:
            total_loss, pde_loss, bc_loss, grad_loss = loss_result
        else:
            total_loss, pde_loss, bc_loss = loss_result
            grad_loss = torch.tensor(0.0)
        
        # Backward pass
        total_loss.backward()
        
        # Gradient clipping - compute norm first, then clip
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 
            float('inf')  # Get actual norm first
        )
        
        if self.use_gradient_clipping and grad_norm > self.gradient_clip_value:
            # Clip gradients if norm exceeds threshold
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 
                self.gradient_clip_value
            )
            # Update norm to clipped value
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 
                float('inf')
            )
        
        self.optimizer.step()
        
        # Compute additional statistics
        pde_residual_mean = pde_residual.detach().mean().item()
        pde_residual_std = pde_residual.detach().std().item()
        bc_error = (V_boundary.squeeze() - boundary_targets).detach()
        bc_error_mean = bc_error.mean().item()
        bc_error_std = bc_error.std().item()
        
        result = {
            'total_loss': total_loss.item(),
            'pde_loss': pde_loss.item(),
            'bc_loss': bc_loss.item(),
            'gradient_norm': grad_norm.item(),
            'pde_residual_mean': pde_residual_mean,
            'pde_residual_std': pde_residual_std,
            'bc_error_mean': bc_error_mean,
            'bc_error_std': bc_error_std
        }
        
        # Add gradient-enhanced loss if used
        if self.loss_fn.use_gradient_enhanced:
            result['grad_loss'] = grad_loss.item()
        
        return result
    
    def train(
        self,
        num_epochs: int,
        num_interior: int = 10000,
        num_boundary: int = 1000,
        batch_size_pde: int = 10000,
        batch_size_bc: int = 1000,
        early_stopping: bool = False,
        patience: int = 5000,
        min_delta: float = 1e-6,
        checkpoint_freq: int = 5000,
        verbose: bool = True,
        use_curriculum: bool = True,
        curriculum_epochs: int = 20000,
        validation_freq: int = 1000,
        num_validation_points: int = 1000,
        config: Optional[Dict] = None,
        seed: Optional[int] = None
    ):
        """
        Train the PINN model.
        
        Args:
            num_epochs: Number of training epochs
            num_interior: Number of interior collocation points
            num_boundary: Number of boundary collocation points
            batch_size_pde: Batch size for PDE points
            batch_size_bc: Batch size for boundary points
            early_stopping: Whether to use early stopping
            patience: Early stopping patience
            min_delta: Minimum change for early stopping
            checkpoint_freq: Frequency of checkpoint saving
            verbose: Whether to print progress
            use_curriculum: Whether to use curriculum learning
            curriculum_epochs: Number of epochs for curriculum learning
            validation_freq: Frequency of validation evaluation
            num_validation_points: Number of validation points to evaluate
        """
        start_time = time.time()
        self.logger.info(f"Starting training for {num_epochs} epochs")
        self.logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Optimizer: {self.optimizer_name}, LR: {self.optimizer.param_groups[0]['lr']}")
        self.logger.info(f"Gradient clipping: {self.use_gradient_clipping} (max_norm={self.gradient_clip_value})")
        self.logger.info(f"Adaptive loss: {self.use_adaptive_loss}")
        self.logger.info(f"Adaptive sampling: {self.use_adaptive_sampling} (freq={self.adaptive_sampling_freq})")
        
        num_assets = self.model.input_dim - 1
        
        # Generate collocation points
        if self.use_adaptive_sampling:
            # Initialize adaptive sampler if not already done
            if self.adaptive_sampler is None:
                from .adaptive_sampling import ResidualBasedAdaptiveSampling
                norm_config = config.get('data', {}).get('normalization', {}) if config else {}
                self.adaptive_sampler = ResidualBasedAdaptiveSampling(
                    initial_num_points=num_interior,
                    adaptive_frequency=self.adaptive_sampling_freq,
                    refinement_ratio=0.3,
                    error_threshold_percentile=0.9
                )
                interior_points = self.adaptive_sampler.initialize_points(
                    S_min=norm_config.get('S_min', 0.0),
                    S_max=norm_config.get('S_max', 200.0),
                    t_min=norm_config.get('t_min', 0.0),
                    t_max=norm_config.get('t_max', 1.0),
                    num_assets=num_assets,
                    seed=seed if seed is not None else 42
                ).to(self.device)
            else:
                interior_points = self.adaptive_sampler.get_points().to(self.device)
            # Still generate boundary points normally
            _, boundary_points = self.preprocessor.sample_collocation_points(
                num_interior=0,
                num_boundary=num_boundary,
                num_assets=num_assets,
                seed=seed if seed is not None else 42
            )
            boundary_points = boundary_points.to(self.device)
        else:
            interior_points, boundary_points = self.preprocessor.sample_collocation_points(
                num_interior=num_interior,
                num_boundary=num_boundary,
                num_assets=num_assets,
                seed=seed if seed is not None else 42
            )
            interior_points = interior_points.to(self.device)
            boundary_points = boundary_points.to(self.device)
        
        # Generate validation points (reduced size to avoid domain mismatch)
        num_validation_points = min(num_validation_points, 500)
        validation_points, _ = self.preprocessor.sample_collocation_points(
            num_interior=num_validation_points,
            num_boundary=0,
            num_assets=num_assets,
            seed=(seed if seed is not None else 42) + 1000
        )
        validation_points = validation_points.to(self.device)
        
        # Compute boundary target values
        S_boundary = boundary_points[:, :-1]
        t_boundary = boundary_points[:, -1:]
        
        # Denormalize S and t for boundary condition computation
        S_boundary_denorm = self.preprocessor.denormalize_S(S_boundary.cpu().numpy())
        t_boundary_denorm = self.preprocessor.denormalize_t(t_boundary.cpu().numpy().flatten())
        S_boundary_denorm_tensor = torch.FloatTensor(S_boundary_denorm).to(self.device)
        t_boundary_denorm_tensor = torch.FloatTensor(t_boundary_denorm).to(self.device)
        
        # Compute boundary targets: different conditions for expiry vs spatial boundaries
        boundary_targets = torch.zeros(len(boundary_points), device=self.device)
        
        # Identify expiry points (t = t_max)
        t_max_denorm = self.preprocessor.denormalize_t(np.array([self.preprocessor.t_max]))
        expiry_mask = torch.abs(t_boundary_denorm_tensor - t_max_denorm[0]) < 1e-6
        
        # At expiry: use payoff function
        if expiry_mask.any():
            boundary_targets[expiry_mask] = self.boundary_conditions.payoff_at_expiry(
                S_boundary_denorm_tensor[expiry_mask]
            )
        
        # At spatial boundaries: use appropriate boundary conditions
        spatial_mask = ~expiry_mask
        if spatial_mask.any():
            S_spatial = S_boundary_denorm_tensor[spatial_mask]
            t_spatial = t_boundary_denorm_tensor[spatial_mask]
            
            # Check if at S=0 or S=S_max boundaries
            S_min_val = self.preprocessor.S_min
            S_max_val = self.preprocessor.S_max
            min_S = torch.min(S_spatial, dim=1)[0]
            max_S = torch.max(S_spatial, dim=1)[0]
            
            # At S ≈ 0: call option value = 0, put option value = K*exp(-r*(T-t))
            at_zero = min_S < 1.0  # Within 1 unit of 0
            if at_zero.any():
                if self.boundary_conditions.payoff_type == "call":
                    boundary_targets[spatial_mask][at_zero] = 0.0
                else:  # put
                    T = self.boundary_conditions.maturity
                    r = self.pde.r.item() if hasattr(self.pde.r, 'item') else float(self.pde.r)
                    tau = T - t_spatial[at_zero]
                    boundary_targets[spatial_mask][at_zero] = self.boundary_conditions.strike * torch.exp(-r * tau)
            
            # At S ≈ S_max: call option value ≈ max(S) - K, put option value = 0
            at_inf = max_S > S_max_val * 0.95  # Within 5% of S_max
            if at_inf.any():
                if self.boundary_conditions.payoff_type == "call":
                    # For rainbow call: max(S) - K
                    if self.boundary_conditions.option_type == "rainbow":
                        if self.boundary_conditions.rainbow_type == "max":
                            max_S_vals = torch.max(S_spatial[at_inf], dim=1)[0]
                            boundary_targets[spatial_mask][at_inf] = torch.clamp(
                                max_S_vals - self.boundary_conditions.strike, min=0.0
                            )
                        else:  # min
                            min_S_vals = torch.min(S_spatial[at_inf], dim=1)[0]
                            boundary_targets[spatial_mask][at_inf] = torch.clamp(
                                min_S_vals - self.boundary_conditions.strike, min=0.0
                            )
                    else:
                        # For basket/asian: approximate with average
                        avg_S = torch.mean(S_spatial[at_inf], dim=1)
                        boundary_targets[spatial_mask][at_inf] = torch.clamp(
                            avg_S - self.boundary_conditions.strike, min=0.0
                        )
                else:  # put
                    boundary_targets[spatial_mask][at_inf] = 0.0
            
            # For points not at extreme boundaries, use payoff as approximation
            neither = ~(at_zero | at_inf)
            if neither.any():
                boundary_targets[spatial_mask][neither] = self.boundary_conditions.payoff_at_expiry(
                    S_spatial[neither]
                )
        
        # Log boundary target statistics for debugging
        self.logger.info(
            f"Boundary targets: min={boundary_targets.min().item():.4f}, "
            f"max={boundary_targets.max().item():.4f}, "
            f"mean={boundary_targets.mean().item():.4f}, "
            f"std={boundary_targets.std().item():.4f}, "
            f"expiry_points={expiry_mask.sum().item()}/{len(boundary_points)}"
        )
        
        # Log initial model predictions on boundary points for scale check
        with torch.no_grad():
            V_boundary_init = self.model(boundary_points)
            self.logger.info(
                f"Initial BC predictions: min={V_boundary_init.min().item():.4f}, "
                f"max={V_boundary_init.max().item():.4f}, "
                f"mean={V_boundary_init.mean().item():.4f}, "
                f"std={V_boundary_init.std().item():.4f}"
            )
            self.logger.info(
                f"Initial BC error: mean={(V_boundary_init.squeeze() - boundary_targets).mean().item():.4f}, "
                f"std={(V_boundary_init.squeeze() - boundary_targets).std().item():.4f}"
            )
        
        self.logger.info(f"Generated {len(interior_points):,} interior and {len(boundary_points):,} boundary points")
        self.logger.info(f"Generated {len(validation_points):,} validation points")
        
        # Curriculum learning: start with more boundary points
        if use_curriculum:
            # Phase 1: More boundary points (early training)
            curriculum_bc_ratio = 5.0  # Use 5x more BC points initially - focus heavily on BC
            curriculum_boundary_size = int(batch_size_bc * curriculum_bc_ratio)
        else:
            curriculum_boundary_size = batch_size_bc
        
        if verbose:
            pbar = tqdm(range(num_epochs), desc="Training PINN")
        else:
            pbar = range(num_epochs)
        
        for epoch in pbar:
            # Curriculum learning: adjust boundary point ratio
            if use_curriculum and epoch < curriculum_epochs:
                # Gradually transition from more BC points to balanced
                progress = epoch / curriculum_epochs
                current_bc_ratio = curriculum_bc_ratio * (1 - progress) + 1.0 * progress
                current_bc_size = int(batch_size_bc * current_bc_ratio)
            else:
                current_bc_size = batch_size_bc
            
            # Sample batches
            interior_idx = np.random.choice(len(interior_points), batch_size_pde, replace=True)
            boundary_idx = np.random.choice(len(boundary_points), current_bc_size, replace=True)
            
            interior_batch = interior_points[interior_idx]
            boundary_batch = boundary_points[boundary_idx]
            boundary_targets_batch = boundary_targets[boundary_idx]
            
            # Training step
            if self.optimizer_name == "lbfgs":
                # L-BFGS requires closure function
                def closure():
                    self.optimizer.zero_grad()
                    # Compute loss
                    num_assets = interior_batch.shape[1] - 1
                    S_interior = interior_batch[:, :num_assets]
                    t_interior = interior_batch[:, num_assets:]
                    S_interior_denorm = self.preprocessor.denormalize_S(S_interior.cpu().numpy())
                    S_interior_denorm = torch.FloatTensor(S_interior_denorm).to(self.device)
                    
                    V_interior = self.model(interior_batch)
                    pde_residual = self.pde.compute_residual_efficient(
                        V_interior, S_interior, t_interior, self.model, S_interior_denorm
                    )
                    V_boundary = self.model(boundary_batch)
                    total_loss, _, _ = self.loss_fn(
                        pde_residual=pde_residual,
                        predicted_values=V_boundary,
                        target_values=boundary_targets_batch
                    )
                    total_loss.backward()
                    return total_loss
                
                self.optimizer.step(closure)
                # Compute losses and statistics for logging
                with torch.no_grad():
                    num_assets = interior_batch.shape[1] - 1
                    S_interior = interior_batch[:, :num_assets]
                    t_interior = interior_batch[:, num_assets:]
                    S_interior_denorm = self.preprocessor.denormalize_S(S_interior.cpu().numpy())
                    S_interior_denorm = torch.FloatTensor(S_interior_denorm).to(self.device)
                    V_interior = self.model(interior_batch)
                    pde_residual = self.pde.compute_residual_efficient(
                        V_interior, S_interior, t_interior, self.model, S_interior_denorm
                    )
                    V_boundary = self.model(boundary_batch)
                    total_loss, pde_loss, bc_loss = self.loss_fn(
                        pde_residual=pde_residual,
                        predicted_values=V_boundary,
                        target_values=boundary_targets_batch
                    )
                    
                    # Compute gradient norm
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        float('inf')
                    )
                    
                    # Compute additional statistics
                    pde_residual_mean = pde_residual.mean().item()
                    pde_residual_std = pde_residual.std().item()
                    bc_error = (V_boundary.squeeze() - boundary_targets_batch).detach()
                    bc_error_mean = bc_error.mean().item()
                    bc_error_std = bc_error.std().item()
                    
                    loss_dict = {
                        'total_loss': total_loss.item(),
                        'pde_loss': pde_loss.item(),
                        'bc_loss': bc_loss.item(),
                        'gradient_norm': grad_norm.item(),
                        'pde_residual_mean': pde_residual_mean,
                        'pde_residual_std': pde_residual_std,
                        'bc_error_mean': bc_error_mean,
                        'bc_error_std': bc_error_std
                    }
            else:
                loss_dict = self.train_step(
                    interior_batch, boundary_batch, boundary_targets_batch
                )
            
            # Update adaptive loss weights
            if self.use_adaptive_loss:
                weights = self.adaptive_loss.update(
                    loss_dict['pde_loss'],
                    loss_dict['bc_loss'],
                    epoch
                )
                self.loss_fn.lambda_pde = weights['lambda_pde']
                self.loss_fn.lambda_bc = weights['lambda_bc']
            
            # Learning rate warmup
            if epoch < self.warmup_epochs:
                warmup_lr = self.initial_lr * (epoch + 1) / self.warmup_epochs
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = warmup_lr
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update learning rate (skip during warmup)
            if self.lr_scheduler is not None and epoch >= self.warmup_epochs:
                if isinstance(self.lr_scheduler, ReduceLROnPlateau):
                    self.lr_scheduler.step(loss_dict['total_loss'])
                else:
                    self.lr_scheduler.step()
            
            # Record history
            self.history['total_loss'].append(loss_dict['total_loss'])
            self.history['pde_loss'].append(loss_dict['pde_loss'])
            self.history['bc_loss'].append(loss_dict['bc_loss'])
            self.history['epoch'].append(epoch)
            self.history['learning_rate'].append(current_lr)
            self.history['gradient_norm'].append(loss_dict.get('gradient_norm', 0.0))
            self.history['pde_residual_mean'].append(loss_dict.get('pde_residual_mean', 0.0))
            self.history['pde_residual_std'].append(loss_dict.get('pde_residual_std', 0.0))
            self.history['bc_error_mean'].append(loss_dict.get('bc_error_mean', 0.0))
            self.history['bc_error_std'].append(loss_dict.get('bc_error_std', 0.0))
            self.history['lambda_pde'].append(self.loss_fn.lambda_pde)
            self.history['lambda_bc'].append(self.loss_fn.lambda_bc)
            
            # Detailed logging
            if epoch % self.log_frequency == 0 or epoch == 0:
                self.logger.info(
                    f"Epoch {epoch:6d} | "
                    f"Loss: {loss_dict['total_loss']:.6e} | "
                    f"PDE: {loss_dict['pde_loss']:.6e} | "
                    f"BC: {loss_dict['bc_loss']:.6e} | "
                    f"Grad: {loss_dict.get('gradient_norm', 0.0):.4f} | "
                    f"LR: {current_lr:.2e} | "
                    f"λ_pde: {self.loss_fn.lambda_pde:.2f} | "
                    f"λ_bc: {self.loss_fn.lambda_bc:.2f}"
                )
                if 'pde_residual_mean' in loss_dict:
                    self.logger.info(
                        f"  PDE residual: mean={loss_dict['pde_residual_mean']:.6e}, "
                        f"std={loss_dict['pde_residual_std']:.6e}"
                    )
                if 'bc_error_mean' in loss_dict:
                    self.logger.info(
                        f"  BC error: mean={loss_dict['bc_error_mean']:.6e}, "
                        f"std={loss_dict['bc_error_std']:.6e}"
                    )
            
            # Adaptive sampling update
            if self.use_adaptive_sampling and self.adaptive_sampler is not None:
                if self.adaptive_sampler.should_adapt(epoch):
                    self.logger.info(f"Adaptive sampling update at epoch {epoch}")
                    # Compute residuals for current interior points
                    residuals = self.adaptive_sampler.compute_residuals(
                        self.model, self.pde, self.preprocessor, str(self.device)
                    )
                    # Adapt points
                    norm_config = config.get('data', {}).get('normalization', {}) if config else {}
                    interior_points = self.adaptive_sampler.adapt_points(
                        residuals,
                        S_min=norm_config.get('S_min', 0.0),
                        S_max=norm_config.get('S_max', 200.0),
                        t_min=norm_config.get('t_min', 0.0),
                        t_max=norm_config.get('t_max', 1.0),
                        num_assets=num_assets,
                        seed=(seed if seed is not None else 42) + epoch
                    ).to(self.device)
                    self.logger.info(f"Adaptive sampling: updated {int(len(interior_points) * 0.3)} points")
            
            # Validation evaluation
            if validation_freq > 0 and (epoch + 1) % validation_freq == 0:
                val_metrics = self._evaluate_validation(validation_points)
                self.logger.info(
                    f"Validation @ epoch {epoch}: "
                    f"PDE loss: {val_metrics['pde_loss']:.6e}, "
                    f"BC loss: {val_metrics['bc_loss']:.6e}"
                )
            
            # Update progress bar
            if verbose:
                pbar.set_postfix({
                    'Loss': f"{loss_dict['total_loss']:.6f}",
                    'PDE': f"{loss_dict['pde_loss']:.6f}",
                    'BC': f"{loss_dict['bc_loss']:.6f}",
                    'Grad': f"{loss_dict.get('gradient_norm', 0.0):.2f}",
                    'LR': f"{current_lr:.2e}"
                })
            
            # Early stopping
            if early_stopping:
                min_delta_val = float(min_delta)  # Ensure it's a float
                if loss_dict['total_loss'] < self.best_loss - min_delta_val:
                    self.best_loss = loss_dict['total_loss']
                    self.best_epoch = epoch
                    self.patience_counter = 0
                    # Save best model
                    self.save_checkpoint(epoch, is_best=True)
                    self.logger.info(f"New best loss: {self.best_loss:.6e} at epoch {epoch}")
                else:
                    self.patience_counter += 1
                    if self.patience_counter >= patience:
                        if verbose:
                            print(f"\nEarly stopping at epoch {epoch}")
                        self.logger.info(
                            f"Early stopping triggered at epoch {epoch}. "
                            f"Best loss: {self.best_loss:.6e} at epoch {self.best_epoch}"
                        )
                        break
            
            # Periodic checkpoint
            if checkpoint_freq > 0 and (epoch + 1) % checkpoint_freq == 0:
                self.save_checkpoint(epoch)
        
        training_time = time.time() - start_time
        if verbose:
            print(f"\nTraining completed in {training_time:.2f} seconds")
        
        self.logger.info(f"Training completed in {training_time:.2f} seconds")
        self.logger.info(f"Final loss: {self.history['total_loss'][-1]:.6e}")
        self.logger.info(f"Best loss: {self.best_loss:.6e} at epoch {self.best_epoch}")
        
        # Log final statistics
        final_pde = np.mean(self.history['pde_loss'][-1000:])
        final_bc = np.mean(self.history['bc_loss'][-1000:])
        self.logger.info(f"Final 1000-epoch averages - PDE: {final_pde:.6e}, BC: {final_bc:.6e}")
        
        return self.history
    
    def _evaluate_validation(self, validation_points: torch.Tensor) -> Dict[str, float]:
        """
        Evaluate model on validation points.
        
        Args:
            validation_points: Validation collocation points
            
        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()
        
        # Sample a subset for efficiency
        num_eval = min(len(validation_points), 1000)
        indices = np.random.choice(len(validation_points), num_eval, replace=False)
        eval_points = validation_points[indices].clone()
        
        # Separate S and t
        num_assets = eval_points.shape[1] - 1
        S_eval = eval_points[:, :num_assets]
        t_eval = eval_points[:, num_assets:]
        
        # Denormalize for PDE computation
        S_eval_denorm = self.preprocessor.denormalize_S(S_eval.detach().cpu().numpy())
        S_eval_denorm = torch.FloatTensor(S_eval_denorm).to(self.device)
        
        # Enable gradients for PDE computation (but don't track for model parameters)
        S_eval = S_eval.requires_grad_(True)
        t_eval = t_eval.requires_grad_(True)
        eval_points = torch.cat([S_eval, t_eval], dim=1)
        
        # Forward pass
        V_eval = self.model(eval_points)
        
        # Compute PDE residual (needs gradients)
        with torch.enable_grad():
            pde_residual = self.pde.compute_residual_efficient(
                V_eval, S_eval, t_eval, self.model, S_eval_denorm
            )
        
        # Compute losses (detach for efficiency)
        with torch.no_grad():
            pde_loss = torch.mean(pde_residual.detach() ** 2).item()
            # For BC loss, we'd need boundary points, so skip for now
            bc_loss = 0.0
        
        self.model.train()
        return {
            'pde_loss': pde_loss,
            'bc_loss': bc_loss
        }
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        if self.checkpoint_dir is None:
            return
        
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
            'best_loss': self.best_loss,
            'best_epoch': self.best_epoch,
            'loss_weights': {
                'lambda_pde': self.loss_fn.lambda_pde,
                'lambda_bc': self.loss_fn.lambda_bc
            },
            'training_config': {
                'optimizer': self.optimizer_name,
                'learning_rate': self.optimizer.param_groups[0]['lr'],
                'use_gradient_clipping': self.use_gradient_clipping,
                'gradient_clip_value': self.gradient_clip_value,
                'use_adaptive_loss': self.use_adaptive_loss
            }
        }
        
        if self.lr_scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.lr_scheduler.state_dict()
        
        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pth"
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, best_path)
            self.logger.info(f"Saved best model checkpoint to {best_path}")
    
    def load_checkpoint(self, checkpoint_path: Path):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'history' in checkpoint:
            self.history = checkpoint['history']
        if 'best_loss' in checkpoint:
            self.best_loss = checkpoint['best_loss']
        if 'scheduler_state_dict' in checkpoint and self.lr_scheduler is not None:
            self.lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        return checkpoint.get('epoch', 0)
    
    def export_training_history_to_csv(self, output_path: Optional[Path] = None) -> Path:
        """
        Export training history to CSV file.
        
        Args:
            output_path: Path to save CSV file. If None, saves to results/training_history.csv
        
        Returns:
            Path to saved CSV file
        """
        if output_path is None:
            results_dir = Path('results')
            results_dir.mkdir(parents=True, exist_ok=True)
            output_path = results_dir / 'training_history.csv'
        else:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Prepare data for CSV
        data = {
            'epoch': self.history['epoch'],
            'total_loss': self.history['total_loss'],
            'pde_loss': self.history['pde_loss'],
            'bc_loss': self.history['bc_loss'],
            'gradient_norm': self.history.get('gradient_norm', [0.0] * len(self.history['epoch'])),
            'learning_rate': self.history.get('learning_rate', [0.0] * len(self.history['epoch'])),
            'pde_residual_mean': self.history.get('pde_residual_mean', [0.0] * len(self.history['epoch'])),
            'pde_residual_std': self.history.get('pde_residual_std', [0.0] * len(self.history['epoch'])),
            'bc_error_mean': self.history.get('bc_error_mean', [0.0] * len(self.history['epoch'])),
            'bc_error_std': self.history.get('bc_error_std', [0.0] * len(self.history['epoch'])),
            'lambda_pde': self.history.get('lambda_pde', [1.0] * len(self.history['epoch'])),
            'lambda_bc': self.history.get('lambda_bc', [1.0] * len(self.history['epoch']))
        }
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Add summary statistics as additional rows
        summary_data = {
            'epoch': ['SUMMARY'],
            'total_loss': [f"min={df['total_loss'].min():.6e}, max={df['total_loss'].max():.6e}, mean={df['total_loss'].mean():.6e}, std={df['total_loss'].std():.6e}"],
            'pde_loss': [f"min={df['pde_loss'].min():.6e}, max={df['pde_loss'].max():.6e}, mean={df['pde_loss'].mean():.6e}, std={df['pde_loss'].std():.6e}"],
            'bc_loss': [f"min={df['bc_loss'].min():.6e}, max={df['bc_loss'].max():.6e}, mean={df['bc_loss'].mean():.6e}, std={df['bc_loss'].std():.6e}"],
            'gradient_norm': [f"min={df['gradient_norm'].min():.6e}, max={df['gradient_norm'].max():.6e}, mean={df['gradient_norm'].mean():.6e}, std={df['gradient_norm'].std():.6e}"],
            'learning_rate': [f"min={df['learning_rate'].min():.6e}, max={df['learning_rate'].max():.6e}, mean={df['learning_rate'].mean():.6e}, std={df['learning_rate'].std():.6e}"],
            'pde_residual_mean': [f"min={df['pde_residual_mean'].min():.6f}, max={df['pde_residual_mean'].max():.6f}, mean={df['pde_residual_mean'].mean():.6f}, std={df['pde_residual_mean'].std():.6f}"],
            'pde_residual_std': [f"min={df['pde_residual_std'].min():.6f}, max={df['pde_residual_std'].max():.6f}, mean={df['pde_residual_std'].mean():.6f}, std={df['pde_residual_std'].std():.6f}"],
            'bc_error_mean': [f"min={df['bc_error_mean'].min():.6f}, max={df['bc_error_mean'].max():.6f}, mean={df['bc_error_mean'].mean():.6f}, std={df['bc_error_mean'].std():.6f}"],
            'bc_error_std': [f"min={df['bc_error_std'].min():.6f}, max={df['bc_error_std'].max():.6f}, mean={df['bc_error_std'].mean():.6f}, std={df['bc_error_std'].std():.6f}"],
            'lambda_pde': [f"min={df['lambda_pde'].min():.6f}, max={df['lambda_pde'].max():.6f}, mean={df['lambda_pde'].mean():.6f}, std={df['lambda_pde'].std():.6f}"],
            'lambda_bc': [f"min={df['lambda_bc'].min():.6f}, max={df['lambda_bc'].max():.6f}, mean={df['lambda_bc'].mean():.6f}, std={df['lambda_bc'].std():.6f}"]
        }
        
        summary_df = pd.DataFrame(summary_data)
        
        # Combine data and summary
        combined_df = pd.concat([df, summary_df], ignore_index=True)
        
        # Save to CSV
        combined_df.to_csv(output_path, index=False)
        
        self.logger.info(f"Training history exported to {output_path}")
        self.logger.info(f"  Total epochs: {len(df)}")
        self.logger.info(f"  Best loss: {self.best_loss:.6e} at epoch {self.best_epoch}")
        
        return output_path
