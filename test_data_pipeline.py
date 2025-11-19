import numpy as np, pandas as pd
from src.data import make_supervised
def test_make_supervised_shape():
    N = 50; seq_len = 10; horizon=3; nfeat=4
    data = {f'f{i+1}': np.random.randn(N) for i in range(nfeat)}
    for h in range(1,horizon+1):
        data[f'target_t+{h}'] = np.random.randn(N)
    df = pd.DataFrame(data)
    Xs, Ys = make_supervised(df, [f'f{i+1}' for i in range(nfeat)], [f'target_t+{h}' for h in range(1,horizon+1)], seq_len=seq_len, horizon=horizon)
    assert Xs.shape[1] == seq_len
    assert Xs.shape[2] == nfeat
    assert Ys.shape[1] == horizon
    print('test_make_supervised_shape passed')
if __name__=='__main__':
    test_make_supervised_shape()