# Physics-Informed Neural Networks for High-Dimensional Exotic Option Pricing

This repository implements Physics-Informed Neural Networks (PINNs) for real-time pricing of high-dimensional exotic options, overcoming the curse of dimensionality in traditional numerical methods.

## Overview

Traditional numerical methods like finite differences or Monte Carlo simulations suffer from the curse of dimensionality, making accurate and real-time valuation of options with many underlying assets (e.g., Rainbow options with N>5 assets) computationally infeasible. This project applies PINNs to overcome this limitation, enabling efficient, meshless valuation of complex, path-dependent or high-dimensional options in real-time.

## Features

- **Multi-dimensional Black-Scholes PDE**: Supports options with N underlying assets (tested up to N=20)
- **Multiple Exotic Option Types**: 
  - Rainbow options (best-of/worst-of N assets)
  - Multi-asset Asian options (path-dependent)
  - Basket options (weighted sum of assets)
- **Real Market Data Integration**: Downloads and preprocesses market data from Yahoo Finance
- **Comprehensive Benchmarks**: 
  - Monte Carlo simulation with variance reduction
  - Analytical solutions (where available)
  - Finite difference methods (low dimensions)
- **Complete Evaluation Suite**:
  - Pricing error metrics (MSE, MAE, RMSE)
  - Computational time analysis
  - Greeks calculation (Delta, Gamma, Vega, Theta, Rho)
- **Publication-Quality Visualizations**: Automated figure generation for results

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd pinn_option_pricing
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

Or install as a package:
```bash
pip install -e .
```

## Project Structure

```
pinn_option_pricing/
├── src/                    # Source code
│   ├── data/              # Data download and preprocessing
│   ├── pde/               # PDE formulation and boundary conditions
│   ├── models/            # PINN architecture
│   ├── training/          # Training loop and loss functions
│   ├── benchmarks/        # Benchmark methods
│   ├── evaluation/        # Metrics and Greeks
│   ├── visualization/     # Plotting and figure generation
│   └── config/            # Configuration files
├── experiments/           # Main experiment scripts
├── data/                  # Data storage
├── figures/               # Generated figures
└── checkpoints/           # Model checkpoints
```

## Usage

### Configuration

Edit `src/config/config.yaml` to configure:
- Model architecture
- Training parameters
- Option parameters (type, strike, maturity)
- Number of assets
- Data sources

### Training a PINN

```bash
python experiments/train_pinn.py --config src/config/config.yaml
```

### Evaluation

```bash
python experiments/evaluate.py --checkpoint checkpoints/model.pth
```

### Comparison with Benchmarks

```bash
python experiments/compare_methods.py --config src/config/config.yaml
```

## Key Components

### PINN Architecture

The PINN uses a fully connected feedforward network that takes asset prices (S₁, ..., Sₙ) and time t as inputs and outputs the option price V. The loss function combines:

1. **PDE Residual Loss**: Penalizes violation of the multi-dimensional Black-Scholes PDE
2. **Boundary Condition Loss**: Enforces payoff conditions at expiry and spatial boundaries

### Multi-Dimensional Black-Scholes PDE

For N assets with correlation matrix ρᵢⱼ, the PDE is:

∂V/∂t + Σᵢ rSᵢ(∂V/∂Sᵢ) + (1/2)Σᵢ,ⱼ ρᵢⱼσᵢσⱼSᵢSⱼ(∂²V/∂Sᵢ∂Sⱼ) - rV = 0

### Evaluation Metrics

- **Pricing Error**: MSE, MAE, RMSE against benchmark prices
- **Computational Time**: Training time, inference time, scaling with dimension N
- **Greeks**: Delta, Gamma, Vega, Theta, Rho via automatic differentiation

## Results

The implementation demonstrates:

- Sub-exponential scaling of computational time with number of assets (vs exponential for traditional methods)
- Accurate pricing for high-dimensional options (N up to 20)
- Real-time inference after training
- Stable Greeks for hedging applications

## References

- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational Physics, 378, 686-707.

## License

[Specify license]

## Contact

[Specify contact information]




