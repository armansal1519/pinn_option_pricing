"""
Evaluation metrics for option pricing.
"""

import numpy as np
import torch
from typing import Dict, Optional
import time


class PricingMetrics:
    """Metrics for pricing error evaluation."""
    
    @staticmethod
    def mse(predicted: np.ndarray, actual: np.ndarray) -> float:
        """Mean Squared Error."""
        return np.mean((predicted - actual) ** 2)
    
    @staticmethod
    def mae(predicted: np.ndarray, actual: np.ndarray) -> float:
        """Mean Absolute Error."""
        return np.mean(np.abs(predicted - actual))
    
    @staticmethod
    def rmse(predicted: np.ndarray, actual: np.ndarray) -> float:
        """Root Mean Squared Error."""
        return np.sqrt(PricingMetrics.mse(predicted, actual))
    
    @staticmethod
    def relative_error(predicted: np.ndarray, actual: np.ndarray) -> np.ndarray:
        """Relative error (predicted - actual) / actual."""
        return (predicted - actual) / (actual + 1e-8)
    
    @staticmethod
    def mean_relative_error(predicted: np.ndarray, actual: np.ndarray) -> float:
        """Mean relative error."""
        return np.mean(np.abs(PricingMetrics.relative_error(predicted, actual)))
    
    @staticmethod
    def max_relative_error(predicted: np.ndarray, actual: np.ndarray) -> float:
        """Maximum relative error."""
        return np.max(np.abs(PricingMetrics.relative_error(predicted, actual)))
    
    @staticmethod
    def compute_all_metrics(
        predicted: np.ndarray,
        actual: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute all pricing error metrics.
        
        Args:
            predicted: Predicted prices
            actual: Actual/benchmark prices
        
        Returns:
            Dictionary of metric names and values
        """
        return {
            'mse': PricingMetrics.mse(predicted, actual),
            'mae': PricingMetrics.mae(predicted, actual),
            'rmse': PricingMetrics.rmse(predicted, actual),
            'mean_relative_error': PricingMetrics.mean_relative_error(predicted, actual),
            'max_relative_error': PricingMetrics.max_relative_error(predicted, actual),
            'mean_predicted': np.mean(predicted),
            'mean_actual': np.mean(actual),
            'std_predicted': np.std(predicted),
            'std_actual': np.std(actual)
        }


class ComputationalMetrics:
    """Metrics for computational performance evaluation."""
    
    @staticmethod
    def measure_time(func, *args, **kwargs):
        """
        Measure execution time of a function.
        
        Args:
            func: Function to measure
            *args: Positional arguments
            **kwargs: Keyword arguments
        
        Returns:
            Tuple of (result, computation_time)
        """
        start_time = time.time()
        result = func(*args, **kwargs)
        computation_time = time.time() - start_time
        return result, computation_time
    
    @staticmethod
    def compute_scaling(
        times: np.ndarray,
        dimensions: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute computational scaling with respect to dimension.
        
        Args:
            times: Computation times for different dimensions
            dimensions: Number of assets (dimensions)
        
        Returns:
            Dictionary with scaling metrics
        """
        # Fit to power law: time = a * N^b
        log_times = np.log(times + 1e-8)
        log_dims = np.log(dimensions)
        
        # Linear regression
        coeffs = np.polyfit(log_dims, log_times, 1)
        exponent = coeffs[0]  # Scaling exponent
        prefactor = np.exp(coeffs[1])
        
        # R-squared
        predicted_log_times = np.polyval(coeffs, log_dims)
        ss_res = np.sum((log_times - predicted_log_times) ** 2)
        ss_tot = np.sum((log_times - np.mean(log_times)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        return {
            'scaling_exponent': exponent,
            'prefactor': prefactor,
            'r_squared': r_squared,
            'fitted_equation': f"time = {prefactor:.4e} * N^{exponent:.2f}"
        }
    
    @staticmethod
    def speedup_factor(time_baseline: float, time_method: float) -> float:
        """
        Compute speedup factor.
        
        Args:
            time_baseline: Baseline computation time
            time_method: Method computation time
        
        Returns:
            Speedup factor (time_baseline / time_method)
        """
        return time_baseline / (time_method + 1e-8)




