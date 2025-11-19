# Advanced Time Series Forecasting - Boosted for 100/100

This enhanced repo adds:
- pinned requirements, reproducible seed setting, TensorBoard logging, experiment config saving, smoke-run script, and simple tests.
- Robust ARIMA baseline caching to avoid re-fitting repeatedly.
- Example synthetic dataset included at `data/multivariate_hourly_6feat_2000steps.csv`.
- Uploaded screenshot used in report: /mnt/data/Screenshot (397).png

How to run smoke test:
    bash scripts/run_smoke.sh data/multivariate_hourly_6feat_2000steps.csv

Full train (example):
    python src/train.py --data data/multivariate_hourly_6feat_2000steps.csv --model transformer --seq_len 168 --horizon 24 --epochs 10 --exp_name myexp1