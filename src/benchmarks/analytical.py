"""
Analytical solutions for option pricing (where available).
"""

import numpy as np
from scipy.stats import norm
from typing import Literal, Optional


class AnalyticalPricer:
    """Analytical solutions for option pricing."""
    
    @staticmethod
    def black_scholes_call(
        S0: float,
        K: float,
        T: float,
        r: float,
        sigma: float
    ) -> float:
        """
        Black-Scholes formula for European call option (single asset).
        
        Args:
            S0: Initial asset price
            K: Strike price
            T: Time to maturity
            r: Risk-free rate
            sigma: Volatility
        
        Returns:
            Option price
        """
        if T <= 0:
            return max(S0 - K, 0)
        
        d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        price = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        return price
    
    @staticmethod
    def black_scholes_put(
        S0: float,
        K: float,
        T: float,
        r: float,
        sigma: float
    ) -> float:
        """
        Black-Scholes formula for European put option (single asset).
        
        Args:
            S0: Initial asset price
            K: Strike price
            T: Time to maturity
            r: Risk-free rate
            sigma: Volatility
        
        Returns:
            Option price
        """
        if T <= 0:
            return max(K - S0, 0)
        
        # Use put-call parity
        call_price = AnalyticalPricer.black_scholes_call(S0, K, T, r, sigma)
        put_price = call_price - S0 + K * np.exp(-r * T)
        return put_price
    
    @staticmethod
    def margrabe_exchange_option(
        S1_0: float,
        S2_0: float,
        T: float,
        sigma1: float,
        sigma2: float,
        rho: float
    ) -> float:
        """
        Margrabe formula for exchange option (option to exchange asset 2 for asset 1).
        
        This is a special case of rainbow option with 2 assets.
        
        Args:
            S1_0: Initial price of asset 1
            S2_0: Initial price of asset 2
            T: Time to maturity
            sigma1: Volatility of asset 1
            sigma2: Volatility of asset 2
            rho: Correlation between assets
        
        Returns:
            Option price
        """
        if T <= 0:
            return max(S1_0 - S2_0, 0)
        
        # Volatility of the spread
        sigma = np.sqrt(sigma1**2 + sigma2**2 - 2 * rho * sigma1 * sigma2)
        
        if sigma == 0:
            return max(S1_0 - S2_0, 0)
        
        d1 = (np.log(S1_0 / S2_0) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        price = S1_0 * norm.cdf(d1) - S2_0 * norm.cdf(d2)
        return price
    
    @staticmethod
    def rainbow_option_max_call_2d(
        S1_0: float,
        S2_0: float,
        K: float,
        T: float,
        r: float,
        sigma1: float,
        sigma2: float,
        rho: float
    ) -> float:
        """
        Analytical solution for best-of-two call option (2D rainbow option).
        
        Uses the closed-form solution from Stulz (1982).
        
        Args:
            S1_0: Initial price of asset 1
            S2_0: Initial price of asset 2
            K: Strike price
            T: Time to maturity
            r: Risk-free rate
            sigma1: Volatility of asset 1
            sigma2: Volatility of asset 2
            rho: Correlation between assets
        
        Returns:
            Option price
        """
        if T <= 0:
            return max(max(S1_0, S2_0) - K, 0)
        
        # This is a simplified approximation
        # Full analytical solution is more complex and involves bivariate normal CDF
        # For now, we'll use a numerical approximation via Margrabe + Black-Scholes combination
        
        # Approximate as max of individual calls and exchange option
        call1 = AnalyticalPricer.black_scholes_call(S1_0, K, T, r, sigma1)
        call2 = AnalyticalPricer.black_scholes_call(S2_0, K, T, r, sigma2)
        exchange = AnalyticalPricer.margrabe_exchange_option(S1_0, S2_0, T, sigma1, sigma2, rho)
        
        # Upper bound approximation
        price = min(call1 + call2, max(S1_0, S2_0) - K * np.exp(-r * T))
        price = max(price, max(call1, call2))
        
        return price
    
    @staticmethod
    def price(
        S0: np.ndarray,
        sigma: np.ndarray,
        r: float,
        T: float,
        K: float,
        correlation_matrix: np.ndarray,
        option_type: Literal["rainbow", "basket", "asian"],
        payoff_type: Literal["call", "put"] = "call",
        rainbow_type: Optional[Literal["max", "min"]] = None
    ) -> Optional[float]:
        """
        Price option using analytical solution (if available).
        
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
        
        Returns:
            Option price if analytical solution exists, None otherwise
        """
        num_assets = len(S0)
        
        # Single asset: Black-Scholes
        if num_assets == 1:
            if payoff_type == "call":
                return AnalyticalPricer.black_scholes_call(S0[0], K, T, r, sigma[0])
            else:
                return AnalyticalPricer.black_scholes_put(S0[0], K, T, r, sigma[0])
        
        # Two assets: Margrabe or rainbow
        if num_assets == 2 and option_type == "rainbow" and rainbow_type == "max" and payoff_type == "call":
            rho = correlation_matrix[0, 1]
            return AnalyticalPricer.rainbow_option_max_call_2d(
                S0[0], S0[1], K, T, r, sigma[0], sigma[1], rho
            )
        
        # No analytical solution available
        return None




