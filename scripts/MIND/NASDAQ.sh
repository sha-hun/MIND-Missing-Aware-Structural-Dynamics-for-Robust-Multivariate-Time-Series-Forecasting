seq_len=96
for pred_len in 24 48
do
for random_seed in 2024
do
    python -u run.py \
      --enc_in 7 \
      --cycle 5 \
      --train_epochs 30 \
      --patience 5 \
      --dropout 0.5 \
      --num_seasonal_components 2 \
      --max_season_length 5 \
      --trend_length 21 \
      --hidden_dim 64 \
      --hidden_dim_mask 64 \
      --d_model 512 \
      --itr 1 --learning_rate 0.001
done
done


seq_len=96
for pred_len in 36 60
do
for random_seed in 2024
do
    python -u run.py \
      --cycle 5 \
      --train_epochs 30 \
      --patience 5 \
      --dropout 0.5 \
      --num_seasonal_components 2 \
      --max_season_length 5 \
      --trend_length 5 \
      --hidden_dim 32 \
      --hidden_dim_mask 32 \
      --d_model 256 \
      --itr 1 --learning_rate 0.001
done