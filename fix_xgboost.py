#!/usr/bin/env python3
"""
Fix XGBoost library path on macOS
Run this once to fix the XGBoost installation
"""
import os
import sys
import subprocess

libomp_path = '/opt/homebrew/opt/libomp/lib/libomp.dylib'
xgboost_lib = None

# Find xgboost library
venv_path = os.path.dirname(os.path.dirname(sys.executable))
xgboost_lib_path = os.path.join(venv_path, 'lib', 'python3.14', 'site-packages', 'xgboost', 'lib', 'libxgboost.dylib')

if os.path.exists(xgboost_lib_path):
    xgboost_lib = xgboost_lib_path
    print(f"Found XGBoost library: {xgboost_lib}")
    
    if os.path.exists(libomp_path):
        print(f"Found libomp: {libomp_path}")
        print("\nFixing library path...")
        try:
            # Use install_name_tool to fix the library path
            result = subprocess.run(
                ['install_name_tool', '-change', 
                 '@rpath/libomp.dylib', libomp_path,
                 xgboost_lib],
                capture_output=True,
                text=True
            )
            if result.returncode == 0:
                print("✅ Successfully fixed XGBoost library path!")
                print("   You can now import xgboost in your notebook.")
            else:
                print(f"⚠️  Error: {result.stderr}")
                print("\nTry running with sudo:")
                print(f"sudo install_name_tool -change @rpath/libomp.dylib {libomp_path} {xgboost_lib}")
        except Exception as e:
            print(f"Error: {e}")
    else:
        print(f"❌ libomp not found at {libomp_path}")
        print("   Install it with: brew install libomp")
else:
    print(f"❌ XGBoost library not found at {xgboost_lib_path}")
    print("   Make sure XGBoost is installed in your venv")

