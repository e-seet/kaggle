# 📦 Installation Guide

## Virtual Environment Setup

This project uses a virtual environment (venv) to manage dependencies.

### Option 1: Install via Notebook (Easiest)

1. **Activate your virtual environment** (if not already active):
   ```bash
   source .venv/bin/activate  # or your venv path
   ```

2. **Open the notebook**:
   ```bash
   jupyter notebook advanced_model.ipynb
   ```

3. **Run CELL 0.5** - It will automatically:
   - Detect your virtual environment
   - Check which packages are installed
   - Install missing packages automatically
   - Show you the status

### Option 2: Install via Requirements File

1. **Activate your virtual environment**:
   ```bash
   source .venv/bin/activate
   ```

2. **Install all packages**:
   ```bash
   pip install -r requirements.txt
   ```

### Option 3: Install via Python Script

1. **Activate your virtual environment**:
   ```bash
   source .venv/bin/activate
   ```

2. **Run the installation script**:
   ```bash
   python install_packages.py
   ```

### Option 4: Install via Bash Script

1. **Activate your virtual environment**:
   ```bash
   source .venv/bin/activate
   ```

2. **Run the bash script**:
   ```bash
   ./install_packages.sh
   ```

## Required Packages

- **TensorFlow** (>=2.10.0) - For LSTM/RNN models
- **scipy** (>=1.7.0) - For optimization
- **xgboost** (>=1.5.0) - For gradient boosting
- **pandas** (>=1.3.0) - Data manipulation
- **numpy** (>=1.21.0) - Numerical computing
- **scikit-learn** (>=0.24.0) - Machine learning
- **matplotlib** (>=3.4.0) - Visualization
- **seaborn** (>=0.11.0) - Statistical visualization
- **jupyter** (>=1.0.0) - Notebook support

## Verify Installation

After installation, verify packages are installed:

```python
import tensorflow as tf
import scipy
import xgboost
import pandas as pd
import numpy as np
import sklearn
import matplotlib
import seaborn

print("✅ All packages installed!")
```

## Troubleshooting

### Package installation fails

If installation fails, try:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Virtual environment not detected

Make sure you've activated your venv:
```bash
source .venv/bin/activate  # Linux/Mac
# or
.venv\Scripts\activate     # Windows
```

### TensorFlow installation issues

If TensorFlow fails to install:
```bash
pip install tensorflow --upgrade
```

### XGBoost on macOS

If XGBoost has issues on macOS, you may need libomp:
```bash
brew install libomp
```

Then reinstall XGBoost:
```bash
pip install xgboost --upgrade
```

## Quick Start

1. Activate venv: `source .venv/bin/activate`
2. Run CELL 0.5 in the notebook (auto-installs everything)
3. Continue with CELL 1 (imports)

That's it! 🚀




