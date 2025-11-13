#!/bin/bash
# Installation script for Hull Tactical Market Prediction
# Run this to install all required packages in your virtual environment
# Make sure your venv is activated first!

echo "=========================================="
echo "Installing Required Packages"
echo "=========================================="
echo ""

# Check if venv is activated
if [ -z "$VIRTUAL_ENV" ]; then
    echo "⚠️  WARNING: No virtual environment detected!"
    echo "   Consider activating your venv first:"
    echo "   source .venv/bin/activate"
    echo ""
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
else
    echo "✅ Virtual environment: $VIRTUAL_ENV"
fi

echo ""

# Install core packages
echo "Installing core packages..."
pip install pandas>=1.3.0 numpy>=1.21.0 matplotlib>=3.4.0 seaborn>=0.11.0 scikit-learn>=0.24.0

# Install TensorFlow for LSTM models
echo ""
echo "Installing TensorFlow (for LSTM/RNN models)..."
pip install tensorflow>=2.10.0

# Install scipy for optimization
echo ""
echo "Installing scipy (for optimization)..."
pip install scipy>=1.7.0

# Install XGBoost (optional but recommended)
echo ""
echo "Installing XGBoost (optional but recommended)..."
pip install xgboost>=1.5.0

# Install Jupyter
echo ""
echo "Installing Jupyter..."
pip install jupyter>=1.0.0

echo ""
echo "=========================================="
echo "✅ Installation Complete!"
echo "=========================================="
echo ""
echo "You can now run the notebook:"
echo "  jupyter notebook advanced_model.ipynb"

