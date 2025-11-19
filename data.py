import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler

def make_supervised(df, feature_cols, target_cols, seq_len=168, horizon=24):
    X_all = df[feature_cols].values
    Y_all = df[target_cols].values  # shape (N, horizon)
    N = len(df)
    Xs, Ys = [], []
    for i in range(0, N - seq_len + 1):
        x = X_all[i:i+seq_len]
        y = Y_all[i+seq_len-1]  # predict from last window the next horizon targets
        Xs.append(x); Ys.append(y)
    Xs = np.stack(Xs)  # (samples, seq_len, n_features)
    Ys = np.stack(Ys)  # (samples, horizon)
    return Xs, Ys

class DataScaler:
    def __init__(self):
        self.scaler = None
    def fit(self, X):
        s = X.reshape(-1, X.shape[-1])
        self.mean_ = s.mean(axis=0); self.std_ = s.std(axis=0) + 1e-6
    def transform(self, X):
        return (X - self.mean_) / self.std_
    def inverse_transform_target(self, y, target_index=0):
        return y * self.std_[target_index] + self.mean_[target_index]