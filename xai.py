import argparse, torch, numpy as np, matplotlib.pyplot as plt, os
from src.models import TransformerForecaster, LSTMWithAttention
from src.data import make_supervised, DataScaler
def plot_attention(att_w, savepath='att.png'):
    a = att_w.squeeze()
    plt.figure(figsize=(8,2)); plt.plot(a); plt.title('Attention weights across input window'); plt.tight_layout(); plt.savefig(savepath); print('Saved', savepath)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--model', choices=['transformer','lstm'], default='lstm')
    parser.add_argument('--example_index', type=int, default=0)
    parser.add_argument('--data', type=str, default='data/multivariate_hourly_6feat_2000steps.csv')
    args = parser.parse_args()
    import pandas as pd
    df = pd.read_csv(args.data)
    feature_cols = [c for c in df.columns if c.startswith('f')]
    target_cols = [c for c in df.columns if c.startswith('target_t+')]
    Xs, Ys = make_supervised(df, feature_cols, target_cols, seq_len=168, horizon=len(target_cols))
    scaler = DataScaler(); scaler.fit(Xs[:int(len(Xs)*0.7)]); Xs = scaler.transform(Xs)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.model == 'transformer':
        model = TransformerForecaster(n_features=Xs.shape[2], horizon=len(target_cols)).to(device)
    else:
        model = LSTMWithAttention(n_features=Xs.shape[2], horizon=len(target_cols)).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    x = torch.tensor(Xs[args.example_index:args.example_index+1], dtype=torch.float32).to(device)
    with torch.no_grad():
        out = model(x)
        if isinstance(out, tuple):
            pred, att = out
        else:
            pred = out; att = None
    print('Prediction shape:', pred.shape)
    if att is not None:
        plot_attention(att.cpu().numpy().squeeze(), savepath=os.path.join(os.path.dirname(args.checkpoint),'pred_attention.png'))
if __name__ == '__main__':
    main()