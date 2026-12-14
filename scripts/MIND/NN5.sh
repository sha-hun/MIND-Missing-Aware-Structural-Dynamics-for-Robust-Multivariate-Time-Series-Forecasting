seq_len=96
for pred_len in 96 192 336 720 12 24 36 48 60
do
for random_seed in 2024
do
    python -u run.py \
      --is_training 1 \
      --features M \
      --cycle 7 \
      --train_epochs 30 \
      --patience 5 \
      --dropout 0.5 \
      --num_seasonal_components 4 \
      --max_season_length 7 \
      --trend_length 7 \
      --hidden_dim 64 \
      --hidden_dim_mask 64 \
      --d_model 256 \
      --loss mae\
      --itr 1 --batch_size 8 --learning_rate 0.001 --random_seed $random_seed
done
done


