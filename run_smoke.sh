#!/bin/bash
DATA=${1:-data/multivariate_hourly_6feat_2000steps.csv}
python -m pip install -r requirements.txt
python src/train.py --data $DATA --model transformer --seq_len 24 --horizon 6 --epochs 1 --batch_size 8 --checkpoint_dir checkpoints --exp_name smoke_test --seed 123