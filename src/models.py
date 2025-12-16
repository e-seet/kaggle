
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import SelectKBest, mutual_info_regression, f_regression
from sklearn.impute import SimpleImputer
import xgboost as xgb

def select_best_features(train_eng, target_col='market_forward_excess_returns', 
                        n_features=100, method='mutual_info'):
    """
    Select best features using statistical tests
    """
    print("=" * 70)
    print("FEATURE SELECTION")
    print("=" * 70)
    
    # Get feature columns
    exclude = ['date_id', 'forward_returns', 'risk_free_rate', 'market_forward_excess_returns']
    feature_cols = [c for c in train_eng.columns if c not in exclude]
    
    # Prepare data
    X = train_eng[feature_cols].copy()
    y = train_eng[target_col].copy()
    
    # Remove rows with missing target
    valid_mask = ~y.isna()
    X = X[valid_mask]
    y = y[valid_mask]
    
    # Replace Infinity with NaN
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    print(f"\nStarting with {len(feature_cols)} features")
    print(f"Valid samples: {len(X)}")
    
    # Handle missing values - Use float32 to save memory if needed
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    
    # Feature selection
    if method == 'mutual_info':
        # Use a subset of data for mutual info if too large to speed up
        if len(X_imputed) > 5000:
            print("Subsampling for mutual info calculation...")
            idx = np.random.choice(len(X_imputed), 5000, replace=False)
            X_subset = X_imputed[idx]
            y_subset = y.iloc[idx]
            selector = SelectKBest(mutual_info_regression, k=min(n_features, len(feature_cols)))
            selector.fit(X_subset, y_subset)
        else:
            selector = SelectKBest(mutual_info_regression, k=min(n_features, len(feature_cols)))
            selector.fit(X_imputed, y)
    else:
        selector = SelectKBest(f_regression, k=min(n_features, len(feature_cols)))
        selector.fit(X_imputed, y)
    
    # Get selected features
    selected_mask = selector.get_support()
    selected_features = [feature_cols[i] for i in range(len(feature_cols)) if selected_mask[i]]
    
    print(f"\n✅ Selected {len(selected_features)} best features")
    
    return selected_features, selector, imputer


class AdvancedPredictor:
    """
    Advanced predictor with ensemble of models and proper feature handling
    """
    
    def __init__(self, selected_features, feature_selector, feature_imputer,
                 model_type='ensemble', use_recent_only=True, recent_years=10):
        self.selected_features = selected_features
        self.feature_selector = feature_selector
        self.feature_imputer = feature_imputer
        self.model_type = model_type
        self.use_recent_only = use_recent_only
        self.recent_years = recent_years
        
        self.models = {}
        self.scaler = RobustScaler()  # More robust to outliers
        self.is_trained = False
    
    def prepare_features(self, df, row_idx, return_all_features=False):
        """Get features for a specific row"""
        # Get all feature columns (before selection)
        exclude = ['date_id', 'forward_returns', 'risk_free_rate', 'market_forward_excess_returns']
        all_feature_cols = [c for c in df.columns if c not in exclude]
        
        # Handle single row vs DataFrame access
        if isinstance(row_idx, int):
            if row_idx > 0 and row_idx < len(df):
                 # We want the features from row i-1 to predict return at row i? 
                 # Wait, logic in notebook:
                 # if row_idx > 0: ... features = df.loc[row_idx - 1 ...
                 # This implies using previous day features to predict today's target?
                 # Standard in this competition seems to be row contains features for 'forward_returns'
                 # checking notebook logic:
                 # prepare_features(train_eng, i) -> target = train_eng.loc[i, 'market_forward_excess_returns']
                 # The notebook logic does `features = df.loc[row_idx - 1 ...` if row_idx > 0.
                 # This is suspicious. 'forward_returns' IS the target.
                 # If we use `row_idx - 1`, we are using YESTERDAY's features to predict TODAY's return. 
                 # BUT 'forward_returns' at index i is usually returns from i to i+1.
                 # Let's keep the notebook logic to ensure reproducibility of the high score.
                 
                 # UPDATE: Re-reading notebook CELL 9 carefully from extraction.
                 # prepare_features says: if row_idx > 0: features = df.loc[row_idx - 1, ...]
                 # This suggests using lagged features manually? 
                 # Or maybe the data structure is shifted. 
                 # Let's STICK TO THE NOTEBOOK LOGIC EXACTLY.
                 
                if return_all_features:
                    features = df.loc[row_idx - 1, all_feature_cols].values.reshape(1, -1)
                else:
                    features = df.loc[row_idx - 1, self.selected_features].values.reshape(1, -1)
            else:
                 # For the very first row, we can't look back? Or maybe just use current?
                 # Notebook: else: features = df.loc[row_idx, ...]
                if return_all_features:
                    features = df.loc[row_idx, all_feature_cols].values.reshape(1, -1)
                else:
                    features = df.loc[row_idx, self.selected_features].values.reshape(1, -1)
        else:
            # Batch mode? Not implemented in notebook.
            pass
            
        return features
    
    def train(self, train_eng, start_idx=1000):
        """Train the model(s)"""
        print("=" * 70)
        print("TRAINING ADVANCED MODEL")
        print("=" * 70)
        
        # Use recent data only if specified
        if self.use_recent_only:
            days_to_use = self.recent_years * 252
            train_eng_subset = train_eng.tail(days_to_use).copy()
            print(f"Using last {self.recent_years} years ({len(train_eng_subset)} days)")
        else:
            train_eng_subset = train_eng.copy()
        
        # Prepare training data
        X_list = []
        y_list = []
        
        print("\nPreparing training data...")
        # Recalculate start_idx based on subset if needed, but notebook just iterates
        # We need to be careful about indices if we subsetted.
        # But 'train_eng_subset' will have original indices if we didn't reset_index.
        # It's safer to iterate through the subset's index.
        
        # NOTE: logic in notebook iterates range(start_idx, len(train_eng)).
        # If we subset, we should respect that.
        
        valid_indices = train_eng_subset.index
        # Filter for start_idx
        valid_indices = [i for i in valid_indices if i >= start_idx]
        
        for i in valid_indices:
            try:
                # Get ALL features first (before selection)
                features = self.prepare_features(train_eng, i, return_all_features=True) # Pass FULL df to access i-1
                target = train_eng.loc[i, 'market_forward_excess_returns']
                
                if not np.isnan(target):
                    X_list.append(features[0])
                    y_list.append(target)
            except Exception as e:
                continue
        
        if len(X_list) < 50:
            print(f"⚠️  Not enough training data! Got {len(X_list)} samples")
            return self
        
        X = np.array(X_list)
        y = np.array(y_list)
        
        # Replace infs
        X = np.nan_to_num(X, posinf=np.nan, neginf=np.nan)
        
        print(f"Training on {len(X)} samples with {X.shape[1]} features")
        
        # Impute missing values (on all features)
        X = self.feature_imputer.transform(X)
        
        # Feature selection (select from imputed features)
        X = self.feature_selector.transform(X)
        
        # Scale
        X = self.scaler.fit_transform(X)
        
        # Train models
        if self.model_type == 'ensemble':
            print("\nTraining ensemble of models...")
            
            # Ridge
            ridge = Ridge(alpha=0.5)
            ridge.fit(X, y)
            self.models['ridge'] = ridge
            
            # Random Forest
            rf = RandomForestRegressor(
                n_estimators=200, 
                max_depth=12,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=1  # Set to 1 to avoid macOS deadlock with PyTorch/XGBoost
            )
            rf.fit(X, y)
            self.models['rf'] = rf
            
            # Gradient Boosting
            gbm = GradientBoostingRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                random_state=42
            )
            gbm.fit(X, y)
            self.models['gbm'] = gbm
            
        self.is_trained = True
        print("✅ Model trained!")
        return self

    def predict_return(self, train_eng, row_idx):
        """Predict expected return for a row"""
        if not self.is_trained:
            return 0.0
        
        try:
            # Get features
            features = self.prepare_features(train_eng, row_idx, return_all_features=True)
            
            # Replace infs
            features = np.nan_to_num(features, posinf=np.nan, neginf=np.nan)
            
            # Impute
            features = self.feature_imputer.transform(features)
            
            # Select
            features = self.feature_selector.transform(features)
            
            # Scale
            features = self.scaler.transform(features)
            
            # Predict
            if self.model_type == 'ensemble':
                preds = []
                if 'ridge' in self.models:
                    preds.append(self.models['ridge'].predict(features)[0])
                if 'rf' in self.models:
                    preds.append(self.models['rf'].predict(features)[0])
                if 'gbm' in self.models:
                    preds.append(self.models['gbm'].predict(features)[0])
                
                return np.mean(preds)
            else:
                return 0.0
                
        except Exception as e:
            # print(f"Prediction error: {e}")
            return 0.0


class XGBoostPredictorFixed(AdvancedPredictor):
    """
    XGBoost-based predictor with fixed dependencies
    """
    def train(self, train_eng, start_idx=1000):
        print("=" * 70)
        print("TRAINING XGBOOST MODEL")
        print("=" * 70)
        
        # Use recent data logic akin to parent, but explicitly:
        if self.use_recent_only:
            days_to_use = self.recent_years * 252
            train_eng_subset = train_eng.tail(days_to_use).copy()
        else:
            train_eng_subset = train_eng.copy()
            
        X_list = []
        y_list = []
        
        valid_indices = [i for i in train_eng_subset.index if i >= start_idx]
        
        for i in valid_indices:
            try:
                features = self.prepare_features(train_eng, i, return_all_features=True)
                target = train_eng.loc[i, 'market_forward_excess_returns']
                
                if not np.isnan(target):
                    X_list.append(features[0])
                    y_list.append(target)
            except:
                continue
                
        if len(X_list) < 50:
            print("Not enough data")
            return self

        X = np.array(X_list)
        y = np.array(y_list)
        
        # Replace infs
        X = np.nan_to_num(X, posinf=np.nan, neginf=np.nan)
        
        # Impute
        X = self.feature_imputer.transform(X)
        
        # Select
        X = self.feature_selector.transform(X)
        
        # Scale
        X = self.scaler.fit_transform(X)
        
        # Train XGBoost
        print("Training XGBoost...")
        model = xgb.XGBRegressor(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='reg:squarederror',
            random_state=42,
            n_jobs=1  # Set to 1 to avoid macOS deadlock with PyTorch/XGBoost
        )
        
        model.fit(X, y)
        self.models['xgb'] = model
        self.is_trained = True
        print("✅ XGBoost trained!")
        return self

    def predict_return(self, train_eng, row_idx):
        if not self.is_trained:
            return 0.0
        
        try:
            features = self.prepare_features(train_eng, row_idx, return_all_features=True)
            features = np.nan_to_num(features, posinf=np.nan, neginf=np.nan)
            features = self.feature_imputer.transform(features)
            features = self.feature_selector.transform(features)
            features = self.scaler.transform(features)
            
            return self.models['xgb'].predict(features)[0]
        except:
            return 0.0
