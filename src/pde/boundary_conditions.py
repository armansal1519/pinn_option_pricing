"""
Boundary conditions and payoff functions for option pricing.
"""

import numpy as np
import torch
from typing import Literal, Optional


class PayoffFunctions:
    """Payoff functions for different option types."""
    
    @staticmethod
    def rainbow_call(
        S: torch.Tensor,
        K: float,
        rainbow_type: Literal["max", "min"] = "max"
    ) -> torch.Tensor:
        """
        Rainbow option payoff: max/min of asset prices.
        
        Args:
            S: Asset prices (batch_size, num_assets)
            K: Strike price
            rainbow_type: 'max' for best-of, 'min' for worst-of
        
        Returns:
            Payoff values (batch_size,)
        """
        if rainbow_type == "max":
            max_S = torch.max(S, dim=1)[0]
            return torch.clamp(max_S - K, min=0.0)
        else:  # min
            min_S = torch.min(S, dim=1)[0]
            return torch.clamp(min_S - K, min=0.0)
    
    @staticmethod
    def rainbow_put(
        S: torch.Tensor,
        K: float,
        rainbow_type: Literal["max", "min"] = "max"
    ) -> torch.Tensor:
        """
        Rainbow option payoff (put).
        
        Args:
            S: Asset prices (batch_size, num_assets)
            K: Strike price
            rainbow_type: 'max' for best-of, 'min' for worst-of
        
        Returns:
            Payoff values (batch_size,)
        """
        if rainbow_type == "max":
            max_S = torch.max(S, dim=1)[0]
            return torch.clamp(K - max_S, min=0.0)
        else:  # min
            min_S = torch.min(S, dim=1)[0]
            return torch.clamp(K - min_S, min=0.0)
    
    @staticmethod
    def basket_call(
        S: torch.Tensor,
        K: float,
        weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Basket option payoff: weighted sum of asset prices.
        
        Args:
            S: Asset prices (batch_size, num_assets)
            K: Strike price
            weights: Option weights (num_assets,) or None for equal weights
        
        Returns:
            Payoff values (batch_size,)
        """
        if weights is None:
            weights = torch.ones(S.shape[1], device=S.device) / S.shape[1]
        else:
            weights = weights.to(S.device)
        
        basket_value = torch.sum(S * weights, dim=1)
        return torch.clamp(basket_value - K, min=0.0)
    
    @staticmethod
    def basket_put(
        S: torch.Tensor,
        K: float,
        weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Basket option payoff (put).
        
        Args:
            S: Asset prices (batch_size, num_assets)
            K: Strike price
            weights: Option weights (num_assets,) or None for equal weights
        
        Returns:
            Payoff values (batch_size,)
        """
        if weights is None:
            weights = torch.ones(S.shape[1], device=S.device) / S.shape[1]
        else:
            weights = weights.to(S.device)
        
        basket_value = torch.sum(S * weights, dim=1)
        return torch.clamp(K - basket_value, min=0.0)
    
    @staticmethod
    def asian_call_arithmetic(
        S: torch.Tensor,
        K: float,
        averaging_paths: torch.Tensor
    ) -> torch.Tensor:
        """
        Asian option payoff (arithmetic average).
        
        Note: This requires the full path for averaging.
        For boundary conditions at expiry, we use the current price as approximation.
        
        Args:
            S: Current asset prices (batch_size, num_assets)
            K: Strike price
            averaging_paths: Full paths for averaging (batch_size, num_periods, num_assets)
                            If None, uses current prices as approximation
        
        Returns:
            Payoff values (batch_size,)
        """
        if averaging_paths is not None:
            # Average over path
            avg_S = torch.mean(averaging_paths, dim=1)  # (batch_size, num_assets)
            avg_price = torch.mean(avg_S, dim=1)  # Average across assets
        else:
            # Approximate with current prices
            avg_price = torch.mean(S, dim=1)
        
        return torch.clamp(avg_price - K, min=0.0)
    
    @staticmethod
    def asian_call_geometric(
        S: torch.Tensor,
        K: float,
        averaging_paths: torch.Tensor
    ) -> torch.Tensor:
        """
        Asian option payoff (geometric average).
        
        Args:
            S: Current asset prices (batch_size, num_assets)
            K: Strike price
            averaging_paths: Full paths for averaging (batch_size, num_periods, num_assets)
        
        Returns:
            Payoff values (batch_size,)
        """
        if averaging_paths is not None:
            # Geometric mean over path
            log_avg_S = torch.mean(torch.log(averaging_paths + 1e-8), dim=1)
            avg_S = torch.exp(log_avg_S)  # (batch_size, num_assets)
            log_avg_price = torch.mean(torch.log(avg_S + 1e-8), dim=1)
            avg_price = torch.exp(log_avg_price)
        else:
            # Approximate with current prices
            log_S = torch.log(S + 1e-8)
            log_avg_price = torch.mean(log_S, dim=1)
            avg_price = torch.exp(log_avg_price)
        
        return torch.clamp(avg_price - K, min=0.0)


class BoundaryConditions:
    """Handle boundary conditions for option pricing."""
    
    def __init__(
        self,
        option_type: Literal["rainbow", "asian", "basket"],
        payoff_type: Literal["call", "put"],
        strike: float,
        maturity: float,
        num_assets: int,
        rainbow_type: Optional[Literal["max", "min"]] = None,
        averaging_type: Optional[Literal["arithmetic", "geometric"]] = None,
        weights: Optional[np.ndarray] = None,
        device: str = "cpu"
    ):
        """
        Initialize boundary conditions.
        
        Args:
            option_type: Type of option ('rainbow', 'asian', 'basket')
            payoff_type: 'call' or 'put'
            strike: Strike price K
            maturity: Time to maturity T
            num_assets: Number of underlying assets
            rainbow_type: For rainbow options, 'max' or 'min'
            averaging_type: For Asian options, 'arithmetic' or 'geometric'
            weights: For basket options, weights array (num_assets,)
            device: Device for tensor operations
        """
        self.option_type = option_type
        self.payoff_type = payoff_type
        self.strike = strike
        self.maturity = maturity
        self.num_assets = num_assets
        self.device = device
        
        # Convert weights to tensor if provided
        if weights is not None:
            self.weights = torch.FloatTensor(weights).to(device)
        else:
            self.weights = None
        
        self.rainbow_type = rainbow_type
        self.averaging_type = averaging_type
    
    def payoff_at_expiry(self, S: torch.Tensor) -> torch.Tensor:
        """
        Compute payoff at expiry (t = T).
        
        Args:
            S: Asset prices at expiry (batch_size, num_assets)
        
        Returns:
            Payoff values (batch_size,)
        """
        S = S.to(self.device)
        
        if self.option_type == "rainbow":
            if self.payoff_type == "call":
                return PayoffFunctions.rainbow_call(S, self.strike, self.rainbow_type)
            else:
                return PayoffFunctions.rainbow_put(S, self.strike, self.rainbow_type)
        
        elif self.option_type == "basket":
            if self.payoff_type == "call":
                return PayoffFunctions.basket_call(S, self.strike, self.weights)
            else:
                return PayoffFunctions.basket_put(S, self.strike, self.weights)
        
        elif self.option_type == "asian":
            # For Asian options at expiry, we approximate with current prices
            # (full path would be needed for proper Asian option)
            if self.averaging_type == "arithmetic":
                return PayoffFunctions.asian_call_arithmetic(S, self.strike, None)
            else:
                return PayoffFunctions.asian_call_geometric(S, self.strike, None)
        
        else:
            raise ValueError(f"Unknown option type: {self.option_type}")
    
    def boundary_at_zero(self, S: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Boundary condition when any asset price goes to zero.
        
        For call options, value goes to 0 when asset goes to 0.
        For put options, value approaches strike.
        
        Args:
            S: Asset prices (batch_size, num_assets)
            t: Time values (batch_size,)
        
        Returns:
            Option values at boundary
        """
        S = S.to(self.device)
        t = t.to(self.device)
        
        # If any asset is zero, apply boundary condition
        min_S = torch.min(S, dim=1)[0]
        
        if self.payoff_type == "call":
            # Call option value is 0 when any asset goes to 0
            return torch.where(min_S < 1e-6, torch.zeros_like(min_S), None)
        else:
            # Put option value approaches strike
            return torch.where(min_S < 1e-6, torch.full_like(min_S, self.strike), None)
    
    def boundary_at_infinity(self, S: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Boundary condition when asset prices go to infinity.
        
        Args:
            S: Asset prices (batch_size, num_assets)
            t: Time values (batch_size,)
        
        Returns:
            Option values at boundary
        """
        S = S.to(self.device)
        t = t.to(self.device)
        
        # If assets go to infinity
        max_S = torch.max(S, dim=1)[0]
        large_S = max_S > 1e6
        
        if self.payoff_type == "call":
            # Call option value approaches asset value
            if self.option_type == "rainbow":
                if self.rainbow_type == "max":
                    payoff = torch.max(S, dim=1)[0] - self.strike
                else:
                    payoff = torch.min(S, dim=1)[0] - self.strike
            elif self.option_type == "basket":
                if self.weights is not None:
                    payoff = torch.sum(S * self.weights, dim=1) - self.strike
                else:
                    payoff = torch.mean(S, dim=1) - self.strike
            else:  # asian
                payoff = torch.mean(S, dim=1) - self.strike
            
            return torch.where(large_S, torch.clamp(payoff, min=0.0), None)
        else:
            # Put option value goes to 0
            return torch.where(large_S, torch.zeros_like(max_S), None)




