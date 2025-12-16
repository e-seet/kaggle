
def sharpe_loss_objective(preds, dtrain):
    """
    Custom objective function for XGBoost to maximize Sharpe Ratio.
    Since XGBoost minimizes loss, we minimize (-Sharpe).
    
    Sharpe = E[R] / Std[R]
    where R = weight * return
    
    Gradient = d(-Sharpe)/d(weight)
    Hessian = d^2(-Sharpe)/d(weight)^2
    """
    labels = dtrain.get_label()
    # preds are the weights output by the model
    
    # We need to compute Sharpe over the batch. 
    # Current batch size in XGB can be small or full.
    # For correct Sharpe, we arguably need the whole valid set, but SGD style works.
    
    # R_i = weight_i * label_i
    # label_i is the 'market_forward_excess_returns'
    
    # To stabilize, we treat 'preds' as raw scores and sigmoid/tanh them?
    # Or just let them be unbounded?
    # Let's assume preds are roughly weights.
    
    # However, XGBoost computes gradients per data point.
    # Sharpe is a portfolio/batch metric.
    # Approx: E[R] ~ mean(w*r), Var[R] ~ E[(w*r)^2] - (E[w*r])^2
    
    # A common approx for Sharpe maximization is:
    # Loss = -(mean(R) - lambda * var(R)) (Mean-Variance)
    # This is easier because derivatives separate nicely if we assume independent samples?
    # Actually, var(R) involves cross terms if we consider portfolio, but here it's time-series.
    # Var(Portfolio) = 1/N * sum((w_i*r_i - mean)^2)
    
    # Let's use Mean-Variance optimization as proxy for Sharpe.
    # Maximize: mu - (gamma/2) * sigma^2
    # Minimize: (gamma/2) * (w*r)^2 - w*r
    # This is essentially weighting returns by their volatility?
    
    # Wait, simple:
    # We want to increase w_i if r_i is positive and high.
    # We want to decrease w_i if r_i is negative.
    # AND we want to penalize w_i if it contributes to Variance.
    
    # Let's try the direct Sharpe gradient (ignoring the mean correction in variance for stability):
    # Sharpe ~ Sum(w*r) / Sqrt(Sum(w^2 * r^2)) (assuming zero mean for variance calc roughly)
    
    # Better: 
    # grad = - r_i / sigma + (mu / sigma^2) * (w_i * r_i^2) ? 
    # This comes from d(mu/sigma)/dw
    
    # Let's implement a robust version:
    # A = Sum(w*r) => Mean Return * N
    # B = Sum((w*r)^2) => Second moment * N
    # Sharpe ~ A / sqrt(B - A^2/N)
    # This is hard for pointwise XGB.
    
    # Alternative: Use "Pseudo-Label" approach?
    # No, let's use the predefined "differentiable sharpe" proxy:
    # Loss = (w*r - Target)^2 ? No.
    
    # Let's use the "Jeff" method (often cited in Kaggle):
    # grad = - returns / (rolling_std) ?
    # That is just scaling returns.
    
    # Let's go with the standard "Weighted Regression" where we predict Return, but weight by 1/Vol?
    # NO. We agreed to predict WEIGHT.
    
    # Let's look at the standard approximation for Sharpe Gradient:
    # d(Sharpe)/dw_i \approx \frac{r_i}{\sigma} - \frac{\mu}{\sigma^2} (r_i - \mu) \frac{d\sigma}{dw_i}
    # If we ignore cross-correlations (time series), d\sigma/dw_i is tricky.
    
    # Let's stick to a simpler proxy:
    # Maximize E[w*r] - lambda * E[(w*r)^2] (Mean - Variance)
    # J = Sum(w_i * r_i) - lambda * Sum(w_i^2 * r_i^2)
    # dJ/dw_i = r_i - 2 * lambda * w_i * r_i^2
    # d^2J/dw_i^2 = - 2 * lambda * r_i^2
    
    # We want to Minimize (-J).
    # grad = - (r_i - 2 * lambda * w_i * r_i^2) = 2*lambda*w_i*r_i^2 - r_i
    # hess = 2 * lambda * r_i^2
    
    # This drives w_i to: w_i = r_i / (2 * lambda * r_i^2) = 1 / (2 * lambda * r_i) ??
    # Wait, if r_i is positive, we want huge weight?
    # No, Variance penalty balances it.
    
    # Let lambda = 1 (can tune this).
    
    # grad = 2 * weights * (labels**2) - labels
    # hess = 2 * (labels**2)
    
    # Validation:
    # If r=0.1, w=0 -> grad = -0.1 (descent direction is +0.1, increase weight)
    # If r=-0.1, w=0 -> grad = +0.1 (descent direction is -0.1, decrease weight)
    # If r=0.1, w=huge -> grad > 0 (decrease weight, penalty kicks in)
    
    weights = preds
    r = labels
    lambda_ = 10.0 # Standardize somewhat? Returns are small (0.001)
    # If returns are ~0.001, r^2 is 1e-6.
    # hess is 2e-6. This is too small for XGBoost (float precision).
    # We should scale returns or lambda.
    # Let's scale lambda s.t. hessian is O(1).
    # lambda = 1e6
    
    lambda_ = 1000.0
    
    grad = 2 * lambda_ * weights * (r**2) - r
    hess = 2 * lambda_ * (r**2)
    
    # Avoid zero hessian
    hess = np.maximum(hess, 1e-6)
    
    return grad, hess

def sharpe_metric(preds, dtrain):
    """
    Evaluation metric for Sharpe Ratio
    """
    labels = dtrain.get_label()
    # preds are weights
    
    returns = preds * labels
    mean = np.mean(returns)
    std = np.std(returns)
    
    sharpe = mean / (std + 1e-6) * np.sqrt(252)
    return 'Sharpe', sharpe
