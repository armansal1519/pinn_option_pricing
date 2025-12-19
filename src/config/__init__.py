"""
Configuration module for PINN option pricing.
"""

import yaml
import os
from pathlib import Path


def load_config(config_path=None):
    """Load configuration from YAML file."""
    if config_path is None:
        # Default to config.yaml in the config directory
        config_dir = Path(__file__).parent
        config_path = config_dir / "config.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def get_default_config():
    """Get default configuration as dictionary."""
    config_dir = Path(__file__).parent
    config_path = config_dir / "config.yaml"
    return load_config(config_path)


__all__ = ["load_config", "get_default_config"]




