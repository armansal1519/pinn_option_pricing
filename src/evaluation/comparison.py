"""
Comparison utilities for benchmarking different methods.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import time


class BenchmarkComparison:
    """Compare different pricing methods."""
    
    def __init__(self):
        """Initialize comparison utility."""
        self.results = {}
    
    def compare_methods(
        self,
        methods: Dict[str, callable],
        test_cases: List[Dict],
        method_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Compare multiple pricing methods on test cases.
        
        Args:
            methods: Dictionary mapping method names to pricing functions
            test_cases: List of test case dictionaries
            method_names: List of method names to compare
        
        Returns:
            DataFrame with comparison results
        """
        if method_names is None:
            method_names = list(methods.keys())
        
        results = []
        
        for i, test_case in enumerate(test_cases):
            for method_name in method_names:
                if method_name not in methods:
                    continue
                
                try:
                    start_time = time.time()
                    price = methods[method_name](**test_case)
                    computation_time = time.time() - start_time
                    
                    results.append({
                        'test_case': i,
                        'method': method_name,
                        'price': price,
                        'computation_time': computation_time
                    })
                except Exception as e:
                    print(f"Error with method {method_name} on test case {i}: {e}")
                    continue
        
        df = pd.DataFrame(results)
        self.results = df
        return df
    
    def compute_statistics(
        self,
        predictions: Dict[str, np.ndarray],
        benchmark_prices: np.ndarray
    ) -> pd.DataFrame:
        """
        Compute statistics comparing predictions to benchmark.
        
        Args:
            predictions: Dictionary mapping method names to predicted prices
            benchmark_prices: Ground truth/benchmark prices
        
        Returns:
            DataFrame with statistics
        """
        stats = []
        
        for method_name, pred_prices in predictions.items():
            errors = pred_prices - benchmark_prices
            relative_errors = errors / (benchmark_prices + 1e-8)
            
            stats.append({
                'method': method_name,
                'mse': np.mean(errors ** 2),
                'mae': np.mean(np.abs(errors)),
                'rmse': np.sqrt(np.mean(errors ** 2)),
                'mean_relative_error': np.mean(np.abs(relative_errors)),
                'max_relative_error': np.max(np.abs(relative_errors)),
                'mean_price': np.mean(pred_prices),
                'std_price': np.std(pred_prices)
            })
        
        return pd.DataFrame(stats)
    
    def scaling_analysis(
        self,
        times_by_dimension: Dict[int, Dict[str, float]]
    ) -> pd.DataFrame:
        """
        Analyze computational scaling with dimension.
        
        Args:
            times_by_dimension: Dictionary mapping dimension N to method computation times
        
        Returns:
            DataFrame with scaling analysis
        """
        data = []
        
        dimensions = sorted(times_by_dimension.keys())
        
        for dim in dimensions:
            for method, time in times_by_dimension[dim].items():
                data.append({
                    'dimension': dim,
                    'method': method,
                    'computation_time': time,
                    'log_dimension': np.log(dim),
                    'log_time': np.log(time + 1e-8)
                })
        
        df = pd.DataFrame(data)
        
        # Compute scaling exponents for each method
        scaling_stats = []
        methods = df['method'].unique()
        
        for method in methods:
            method_data = df[df['method'] == method]
            if len(method_data) >= 2:
                # Fit power law
                coeffs = np.polyfit(
                    method_data['log_dimension'],
                    method_data['log_time'],
                    1
                )
                scaling_stats.append({
                    'method': method,
                    'scaling_exponent': coeffs[0],
                    'prefactor': np.exp(coeffs[1])
                })
        
        return df, pd.DataFrame(scaling_stats)




