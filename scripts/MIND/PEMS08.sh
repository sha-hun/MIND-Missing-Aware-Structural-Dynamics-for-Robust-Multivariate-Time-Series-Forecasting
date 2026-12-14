seq_len=96
for pred_len in 96 192 336 720 12 24 36 48 60
do
for random_seed in 2024
do
    python -u run.py \
      --cycle 288 \
      --train_epochs 30 \
      --patience 5 \
      --dropout 0.5 \
      --num_seasonal_components 4 \
      --max_season_length 288 \
      --trend_length 2016 \
      --hidden_dim 64 \
      --hidden_dim_mask 64 \
      --d_model 512 \
      --itr 1 --batch_size 256 --learning_rate 0.001 --random_seed $random_seed
done
done


