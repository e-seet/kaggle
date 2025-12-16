
"""
Deep Learning models for market prediction using PyTorch.
Includes LSTM and MLP (Feed-Forward).
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import RobustScaler, StandardScaler
import copy

def sharpe_loss(outputs, targets):
    # outputs = weights (allocation)
    # targets = returns
    # Loss = -Sharpe = -(mean(R_p) / std(R_p))
    # R_p = weights * returns
    
    # Avoid div by zero
    # We assume 'outputs' are raw allocations (e.g. sigmoid * 2.0)
    
    portfolio_returns = outputs * targets
    
    mean_ret = torch.mean(portfolio_returns)
    std_ret = torch.std(portfolio_returns) + 1e-6
    
    # Annualized Sharpe (assuming daily data, 252 days)
    # We want to maximize Sharpe, so minimize -Sharpe
    loss = -(mean_ret / std_ret) * np.sqrt(252)
    return loss

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers, 
            batch_first=True, 
            dropout=dropout
        )
        self.fc = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]
        out = self.fc(out)
        return out

class MLPModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, dropout=0.2):
        super(MLPModel, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.bn2 = nn.BatchNorm1d(hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, 1)
        
    def forward(self, x):
        out = self.fc1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.fc3(out)
        return out

class LSTMPredictor:
    """LSTM Predictor wrapper."""
    def __init__(self, selected_features, seq_len=10, hidden_size=64, num_layers=2, dropout=0.2, epochs=20, lr=0.001, batch_size=64):
        self.selected_features = selected_features
        self.seq_len = seq_len
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.model = None
        self.scaler = RobustScaler()
        self.is_trained = False
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_type = 'lstm'
        
    def train(self, train_eng, start_idx=1000):
        # ... (Same as before but omitted for brevity if not using) ...
        pass
    def predict_return(self, train_eng, row_idx):
        pass

class MLPPredictor:
    """
    Feed-Forward Neural Network Predictor.
    Faster than LSTM, good for tabular diversity.
    """
    
    def __init__(self, selected_features, hidden_size=128, dropout=0.3, epochs=20, lr=0.001, batch_size=128):
        self.selected_features = selected_features
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        
        self.model = None
        self.scaler = RobustScaler()
        self.is_trained = False
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_type = 'mlp'
        
    def train(self, train_eng, start_idx=1000):
        print(f"Training MLP Predictor on {self.device}...")
        
        valid_data = train_eng.iloc[start_idx:].copy()
        valid_data = valid_data.dropna(subset=['market_forward_excess_returns'] + self.selected_features)
        
        X_raw = valid_data[self.selected_features].values
        X_raw = np.nan_to_num(X_raw)
        y_raw = valid_data['market_forward_excess_returns'].values
        
        X_scaled = self.scaler.fit_transform(X_raw)
        
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        y_tensor = torch.FloatTensor(y_raw).reshape(-1, 1).to(self.device)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=0)  # num_workers=0 to avoid macOS deadlock
        
        input_size = len(self.selected_features)
        self.model = MLPModel(input_size, self.hidden_size, self.dropout).to(self.device)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        
        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0
            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                outputs = self.model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            if (epoch+1) % 5 == 0:
                print(f"   Epoch {epoch+1}/{self.epochs}, Loss: {total_loss/len(loader):.6f}")
                
        self.is_trained = True
        return self

    def predict_return(self, train_eng, row_idx):
        if not self.is_trained or self.model is None:
            return 0.0
            
        try:
            # Row predictions
            # Extract features for this row
            if row_idx not in train_eng.index: return 0.0
            
            row_data = train_eng.loc[[row_idx], self.selected_features].values
            row_data = np.nan_to_num(row_data)
            
            X_scaled = self.scaler.transform(row_data)
            X_tensor = torch.FloatTensor(X_scaled).to(self.device)
            
            self.model.eval()
            with torch.no_grad():
                pred = self.model(X_tensor)
                
            return pred.item()
        except:
            return 0.0

class SharpeMLPPredictor(MLPPredictor):
    """
    MLP that optimizes Sharpe Ratio directly.
    Outputs: Allocation (0 to 2.0).
    """
    def __init__(self, selected_features, hidden_size=128, dropout=0.3, epochs=20, lr=0.001, batch_size=252*5):
        # Large batch size is crucial for Sharpe stability
        super().__init__(selected_features, hidden_size, dropout, epochs, lr, batch_size)
    
    def train(self, train_eng, start_idx=1000):
        print(f"Training Sharpe MLP on {self.device}...")
        
        valid_data = train_eng.iloc[start_idx:].copy()
        # We need returns as target, not excess returns (or excess if we want Sharpe of Excess)
        # Using market_forward_excess_returns is standard for competition metric.
        valid_data = valid_data.dropna(subset=['market_forward_excess_returns'] + self.selected_features)
        
        X_raw = valid_data[self.selected_features].values
        X_raw = np.nan_to_num(X_raw)
        y_raw = valid_data['market_forward_excess_returns'].values
        
        X_scaled = self.scaler.fit_transform(X_raw)
        
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        y_tensor = torch.FloatTensor(y_raw).reshape(-1, 1).to(self.device)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        # Shuffle=True breaks temporal coherence for Sharpe?
        # Actually Sharpe of a batch is independent of order if batch is large enough sample.
        # But for time-series, maybe Shuffle=False is safer?
        # Let's use Shuffle=True for IID assumption of "regimes".
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=0)
        
        input_size = len(self.selected_features)
        # Output layer: We want 0-2 allocation.
        # Standard MLP ends with Linear. We add Sigmoid * 2.0 in the training loop or model?
        # Let's modify the model class or just strictly learn it? 
        # Better to enforce range.
        self.model = MLPModel(input_size, self.hidden_size, self.dropout)
        
        # Add sigmoid output capability?
        # Let's just create a custom model structure here or subclass MLPModel
        # For simplicity, we use the existing MLPModel which outputs raw linear.
        # We will wrap the output in sigmoid * 2.0 during forward pass.
        
        self.model.to(self.device)
        
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        
        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0
            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                
                raw_out = self.model(X_batch)
                # Enforce allocation constraints (0 to 2.0)
                allocs = torch.sigmoid(raw_out) * 2.0 
                
                loss = sharpe_loss(allocs, y_batch)
                
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            if (epoch+1) % 5 == 0:
                print(f"   Epoch {epoch+1}/{self.epochs}, Sharpe Loss: {total_loss/len(loader):.6f}")
                
        self.is_trained = True
        return self

    def predict_return(self, train_eng, row_idx):
        # This actually predicts ALLOCATION now.
        if not self.is_trained or self.model is None:
            return 1.0 # Default neutral
            
        try:
            if row_idx not in train_eng.index: return 1.0
            
            row_data = train_eng.loc[[row_idx], self.selected_features].values
            row_data = np.nan_to_num(row_data)
            
            X_scaled = self.scaler.transform(row_data)
            X_tensor = torch.FloatTensor(X_scaled).to(self.device)
            
            self.model.eval()
            with torch.no_grad():
                raw_out = self.model(X_tensor)
                alloc = torch.sigmoid(raw_out) * 2.0
                
            return alloc.item()
        except:
            return 1.0
