#!/usr/bin/env python3
"""
Installation script for Hull Tactical Market Prediction
Run this to install all required packages in your virtual environment
Usage: python install_packages.py
       (Make sure your venv is activated first!)
"""

import subprocess
import sys
import os

def install_package(package):
    """Install a package using pip in the current environment"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        return True
    except subprocess.CalledProcessError:
        return False

def main():
    # Check if we're in a virtual environment
    venv_active = hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix)
    venv_path = sys.prefix
    
    print("=" * 70)
    print("INSTALLING REQUIRED PACKAGES")
    print("=" * 70)
    if venv_active:
        print(f"✅ Virtual environment detected: {venv_path}")
    else:
        print("⚠️  WARNING: No virtual environment detected!")
        print("   Consider activating your venv first:")
        print("   source .venv/bin/activate  # or your venv path")
    print(f"Python: {sys.executable}")
    print()
    
    packages = [
        ("pandas>=1.3.0", "pandas"),
        ("numpy>=1.21.0", "numpy"),
        ("matplotlib>=3.4.0", "matplotlib"),
        ("seaborn>=0.11.0", "seaborn"),
        ("scikit-learn>=0.24.0", "scikit-learn"),
        ("tensorflow>=2.10.0", "tensorflow"),
        ("scipy>=1.7.0", "scipy"),
        ("xgboost>=1.5.0", "xgboost"),
        ("jupyter>=1.0.0", "jupyter"),
    ]
    
    failed = []
    
    for package_spec, package_name in packages:
        print(f"Installing {package_name}...")
        if install_package(package_spec):
            print(f"  ✅ {package_name} installed successfully")
        else:
            print(f"  ❌ Failed to install {package_name}")
            failed.append(package_name)
        print()
    
    print("=" * 70)
    if failed:
        print(f"⚠️  Failed to install: {', '.join(failed)}")
        print("   Try installing manually:")
        print(f"   pip install {' '.join(failed)}")
    else:
        print("✅ All packages installed successfully!")
    print("=" * 70)

if __name__ == "__main__":
    main()

