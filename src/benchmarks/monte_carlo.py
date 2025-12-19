"""
Monte Carlo simulation for option pricing benchmark.
"""

import numpy as np
import torch
from typing import Optional, Literal, Tuple
from scipy.stats import norm
import time


class MonteCarloPricer:
    """Monte Carlo simulation for multi-dimensional option pricing."""
    
    def __init__(
        self,
        num_simulations: int = 1000000,
        num_time_steps: int = 252,
        use_quasi_monte_carlo: bool = True,
        use_variance_reduction: bool = True,
        variance_reduction_method: Literal["antithetic", "control_variate"] = "antithetic"
    ):
        """
        Initialize Monte Carlo pricer.
        
        Args:
            num_simulations: Number of simulation paths
            num_time_steps: Number of time steps
            use_quasi_monte_carlo: Whether to use Sobol sequences (quasi-MC)
            use_variance_reduction: Whether to use variance reduction
            variance_reduction_method: Method for variance reduction
        """
        self.num_simulations = num_simulations
        self.num_time_steps = num_time_steps
        self.use_quasi_monte_carlo = use_quasi_monte_carlo
        self.use_variance_reduction = use_variance_reduction
        self.variance_reduction_method = variance_reduction_method
    
    def generate_paths(
        self,
        S0: np.ndarray,
        sigma: np.ndarray,
        r: float,
        T: float,
        correlation_matrix: np.ndarray,
        seed: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate correlated asset paths.
        
        Args:
            S0: Initial prices (num_assets,)
            sigma: Volatilities (num_assets,)
            r: Risk-free rate
            T: Time to maturity
            correlation_matrix: Correlation matrix (num_assets, num_assets)
            seed: Random seed
        
        Returns:
            Asset paths (num_simulations, num_time_steps+1, num_assets)
        """
        if seed is not None:
            np.random.seed(seed)
        
        num_assets = len(S0)
        dt = T / self.num_time_steps
        
        # Cholesky decomposition for correlation
        try:
            L = np.linalg.cholesky(correlation_matrix)
        except np.linalg.LinAlgError:
            # If not positive definite, use eigendecomposition
            eigenvals, eigenvecs = np.linalg.eigh(correlation_matrix)
            eigenvals = np.maximum(eigenvals, 1e-8)  # Ensure positive (avoid numerical issues)
            L = eigenvecs @ np.diag(np.sqrt(eigenvals))
        
        # Check for NaN or Inf in L
        if np.any(np.isnan(L)) or np.any(np.isinf(L)):
            # Fallback to identity if correlation matrix is invalid
            L = np.eye(num_assets)
        
        # Initialize paths
        paths = np.zeros((self.num_simulations, self.num_time_steps + 1, num_assets))
        paths[:, 0, :] = S0
        
        # Generate random numbers
        if self.use_quasi_monte_carlo:
            try:
                from scipy.stats import qmc
                # Sobol requires n to be power of 2, so round up
                total_samples = self.num_simulations * self.num_time_steps
                power_of_2 = 2 ** int(np.ceil(np.log2(total_samples)))
                
                sobol = qmc.Sobol(d=num_assets, seed=seed)
                random_numbers = sobol.random(n=power_of_2)
                # Take only what we need
                random_numbers = random_numbers[:total_samples]
                # Transform to standard normal
                random_numbers = norm.ppf(np.clip(random_numbers, 1e-8, 1-1e-8))  # Clip to avoid inf
                random_numbers = random_numbers.reshape(self.num_simulations, self.num_time_steps, num_assets)
            except (ImportError, Exception) as e:
                # Fallback to standard random if scipy.stats.qmc not available or error
                if seed is not None:
                    np.random.seed(seed)
                random_numbers = np.random.randn(self.num_simulations, self.num_time_steps, num_assets)
        else:
            if seed is not None:
                np.random.seed(seed)
            random_numbers = np.random.randn(self.num_simulations, self.num_time_steps, num_assets)
        
        # Generate paths
        for t in range(1, self.num_time_steps + 1):
            # Correlated random shocks
            Z = random_numbers[:, t-1, :] @ L.T
            
            # Geometric Brownian motion
            for i in range(num_assets):
                drift = (r - 0.5 * sigma[i]**2) * dt
                diffusion = sigma[i] * np.sqrt(dt) * Z[:, i]
                paths[:, t, i] = paths[:, t-1, i] * np.exp(drift + diffusion)
        
        return paths
    
    def rainbow_option_payoff(
        self,
        S_T: np.ndarray,
        K: float,
        option_type: Literal["call", "put"],
        rainbow_type: Literal["max", "min"] = "max"
    ) -> np.ndarray:
        """
        Compute rainbow option payoff.
        
        Args:
            S_T: Asset prices at expiry (num_simulations, num_assets)
            K: Strike price
            option_type: 'call' or 'put'
            rainbow_type: 'max' for best-of, 'min' for worst-of
        
        Returns:
            Payoffs (num_simulations,)
        """
        if rainbow_type == "max":
            max_S = np.max(S_T, axis=1)
        else:
            max_S = np.min(S_T, axis=1)
        
        if option_type == "call":
            return np.maximum(max_S - K, 0)
        else:
            return np.maximum(K - max_S, 0)
    
    def basket_option_payoff(
        self,
        S_T: np.ndarray,
        K: float,
        option_type: Literal["call", "put"],
        weights: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Compute basket option payoff.
        
        Args:
            S_T: Asset prices at expiry (num_simulations, num_assets)
            K: Strike price
            option_type: 'call' or 'put'
            weights: Option weights (num_assets,) or None for equal weights
        
        Returns:
            Payoffs (num_simulations,)
        """
        if weights is None:
            weights = np.ones(S_T.shape[1]) / S_T.shape[1]
        
        basket_value = np.sum(S_T * weights, axis=1)
        
        if option_type == "call":
            return np.maximum(basket_value - K, 0)
        else:
            return np.maximum(K - basket_value, 0)
    
    def asian_option_payoff(
        self,
        paths: np.ndarray,
        K: float,
        option_type: Literal["call", "put"],
        averaging_type: Literal["arithmetic", "geometric"] = "arithmetic"
    ) -> np.ndarray:
        """
        Compute Asian option payoff.
        
        Args:
            paths: Asset paths (num_simulations, num_time_steps+1, num_assets)
            K: Strike price
            option_type: 'call' or 'put'
            averaging_type: 'arithmetic' or 'geometric'
        
        Returns:
            Payoffs (num_simulations,)
        """
        if averaging_type == "arithmetic":
            avg_S = np.mean(paths, axis=1)  # Average over time
            avg_price = np.mean(avg_S, axis=1)  # Average across assets
        else:  # geometric
            log_S = np.log(paths + 1e-8)
            log_avg_S = np.mean(log_S, axis=1)
            avg_S = np.exp(log_avg_S)
            log_avg_price = np.mean(np.log(avg_S + 1e-8), axis=1)
            avg_price = np.exp(log_avg_price)
        
        if option_type == "call":
            return np.maximum(avg_price - K, 0)
        else:
            return np.maximum(K - avg_price, 0)
    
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
        averaging_type: Optional[Literal["arithmetic", "geometric"]] = None,
        weights: Optional[np.ndarray] = None,
        seed: Optional[int] = None
    ) -> Tuple[float, float, float]:
        """
        Price option using Monte Carlo simulation.
        
        Args:
            S0: Initial prices (num_assets,)
            sigma: Volatilities (num_assets,)
            r: Risk-free rate
            T: Time to maturity
            K: Strike price
            correlation_matrix: Correlation matrix (num_assets, num_assets)
            option_type: Type of option ('rainbow', 'basket', 'asian')
            payoff_type: 'call' or 'put'
            rainbow_type: For rainbow options, 'max' or 'min'
            averaging_type: For Asian options, 'arithmetic' or 'geometric'
            weights: For basket options, weights array
            seed: Random seed
        
        Returns:
            Tuple of (price, standard_error, computation_time)
        """
        start_time = time.time()
        
        # Generate paths
        paths = self.generate_paths(S0, sigma, r, T, correlation_matrix, seed)
        S_T = paths[:, -1, :]  # Prices at expiry
        
        # Compute payoffs
        if option_type == "rainbow":
            payoffs = self.rainbow_option_payoff(S_T, K, payoff_type, rainbow_type)
        elif option_type == "basket":
            payoffs = self.basket_option_payoff(S_T, K, payoff_type, weights)
        elif option_type == "asian":
            payoffs = self.asian_option_payoff(paths, K, payoff_type, averaging_type)
        else:
            raise ValueError(f"Unknown option type: {option_type}")
        
        # Variance reduction
        if self.use_variance_reduction and self.variance_reduction_method == "antithetic":
            # Generate antithetic paths
            paths_antithetic = self.generate_paths(S0, sigma, r, T, correlation_matrix, seed=None)
            S_T_antithetic = paths_antithetic[:, -1, :]
            
            if option_type == "rainbow":
                payoffs_antithetic = self.rainbow_option_payoff(S_T_antithetic, K, payoff_type, rainbow_type)
            elif option_type == "basket":
                payoffs_antithetic = self.basket_option_payoff(S_T_antithetic, K, payoff_type, weights)
            elif option_type == "asian":
                payoffs_antithetic = self.asian_option_payoff(paths_antithetic, K, payoff_type, averaging_type)
            
            # Average of original and antithetic
            payoffs = 0.5 * (payoffs + payoffs_antithetic)
        
        # Discount and compute expectation
        discounted_payoffs = np.exp(-r * T) * payoffs
        price = np.mean(discounted_payoffs)
        
        # Standard error
        standard_error = np.std(discounted_payoffs) / np.sqrt(self.num_simulations)
        
        computation_time = time.time() - start_time
        
        return price, standard_error, computation_time




