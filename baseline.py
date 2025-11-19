import pandas as pd, numpy as np
from statsmodels.tsa.arima.model import ARIMA
import joblib, os

def persistence_baseline(df, feature='f1', horizon=24):
    vals = df[feature].values
    preds = []
    for i in range(len(vals)-horizon):
        last = vals[i] if i>=0 else vals[0]
        preds.append([last]*horizon)
    return np.array(preds)

def arima_baseline(df, feature='f1', order=(2,1,2), horizon=24, train_size=0.7, cache_dir='baseline_cache'):
    os.makedirs(cache_dir, exist_ok=True)
    vals = df[feature].values
    n = len(vals); tr = int(n*train_size); preds = []
    for i in range(tr, n-horizon):
        cache_key = f'arima_{feature}_{i}_{order[0]}_{order[1]}_{order[2]}.pkl'
        cache_path = os.path.join(cache_dir, cache_key)
        train_series = vals[:i]
        try:
            if os.path.exists(cache_path):
                model = joblib.load(cache_path)
                fcast = model.forecast(steps=horizon)
            else:
                model = ARIMA(train_series, order=order).fit(method='innovations_mle', disp=0)
                joblib.dump(model, cache_path)
                fcast = model.forecast(steps=horizon)
        except Exception as e:
            fcast = np.array([train_series[-1]]*horizon)
        preds.append(fcast)
    return np.array(preds)