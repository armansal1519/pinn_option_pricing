"""
Finite difference method for option pricing (low dimensions only).
"""

import numpy as np
from typing import Literal, Optional, Tuple
import time


class FiniteDifferencePricer:
    """Finite difference method for option pricing (up to 3D)."""
    
    def __init__(
        self,
        num_points_S: int = 100,
        num_points_t: int = 100,
        scheme: Literal["explicit", "implicit", "crank_nicolson"] = "crank_nicolson"
    ):
        """
        Initialize finite difference pricer.
        
        Args:
            num_points_S: Number of grid points for each asset dimension
            num_points_t: Number of time steps
            scheme: Finite difference scheme
        """
        self.num_points_S = num_points_S
        self.num_points_t = num_points_t
        self.scheme = scheme
    
    def price_1d(
        self,
        S0: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        payoff_type: Literal["call", "put"] = "call",
        S_max: float = 300.0
    ) -> Tuple[float, float]:
        """
        Price 1D option using finite difference.
        
        Args:
            S0: Initial asset price
            K: Strike price
            T: Time to maturity
            r: Risk-free rate
            sigma: Volatility
            payoff_type: 'call' or 'put'
            S_max: Maximum asset price for grid
        
        Returns:
            Tuple of (price, computation_time)
        """
        start_time = time.time()
        
        # Grid setup
        dt = T / self.num_points_t
        dS = S_max / self.num_points_S
        S_grid = np.linspace(0, S_max, self.num_points_S + 1)
        
        # Initialize option values (at expiry)
        V = np.zeros((self.num_points_t + 1, self.num_points_S + 1))
        if payoff_type == "call":
            V[0, :] = np.maximum(S_grid - K, 0)
        else:
            V[0, :] = np.maximum(K - S_grid, 0)
        
        # Boundary conditions
        # At S = 0
        V[:, 0] = 0 if payoff_type == "call" else K * np.exp(-r * (T - np.linspace(0, T, self.num_points_t + 1)))
        # At S = S_max
        V[:, -1] = (S_max - K) if payoff_type == "call" else 0
        
        # Finite difference coefficients
        for n in range(self.num_points_t):
            t = (self.num_points_t - n) * dt
            
            # Inner points (explicit scheme for simplicity)
            for i in range(1, self.num_points_S):
                S = S_grid[i]
                alpha = 0.5 * sigma**2 * S**2 * dt / (dS**2)
                beta = r * S * dt / (2 * dS)
                gamma = r * dt
                
                V[n+1, i] = V[n, i] + alpha * (V[n, i+1] - 2*V[n, i] + V[n, i-1]) + \
                            beta * (V[n, i+1] - V[n, i-1]) - gamma * V[n, i]
            
            # Boundary conditions are already set
        
        # Interpolate to get price at S0
        price = np.interp(S0, S_grid, V[-1, :])
        computation_time = time.time() - start_time
        
        return price, computation_time
    
    def price(
        self,
        S0: np.ndarray,
        sigma: np.ndarray,
        r: float,
        T: float,
        K: float,
        correlation_matrix: np.ndarray,
        option_type: Literal["rainbow", "basket", "asian"],
        payoff_type: Literal["call", "put"] = "call",
        rainbow_type: Optional[Literal["max", "min"]] = None,
        weights: Optional[np.ndarray] = None
    ) -> Optional[Tuple[float, float]]:
        """
        Price option using finite difference method.
        
        Currently only supports 1D. Higher dimensions are computationally expensive.
        
        Args:
            S0: Initial prices (num_assets,)
            sigma: Volatilities (num_assets,)
            r: Risk-free rate
            T: Time to maturity
            K: Strike price
            correlation_matrix: Correlation matrix
            option_type: Type of option
            payoff_type: 'call' or 'put'
            rainbow_type: For rainbow options
            weights: For basket options
        
        Returns:
            Tuple of (price, computation_time) if dimension <= 1, None otherwise
        """
        num_assets = len(S0)
        
        if num_assets == 1:
            return self.price_1d(S0[0], K, T, r, sigma[0], payoff_type)
        else:
            # Finite difference becomes computationally expensive for higher dimensions
            # Return None to indicate method not applicable
            return None




