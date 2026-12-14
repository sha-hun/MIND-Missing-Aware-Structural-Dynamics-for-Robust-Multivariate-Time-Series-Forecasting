seq_len=96
for pred_len in 24 48
do
for random_seed in 2024
do
    python -u run.py \
      --is_training 1 \
      --features M \
      --cycle 52 \
      --train_epochs 30 \
      --patience 5 \
      --dropout 0.5 \
      --num_seasonal_components 4 \
      --max_season_length 52 \
      --trend_length 104 \
      --hidden_dim 128 \
      --hidden_dim_mask 128 \
      --d_model 512 \
      --itr 1 --learning_rate 0.001
done
done


seq_len=96
for pred_len in 36
do
for random_seed in 2024
do
    python -u run.py \
      --is_training 1 \
      --features M \
      --cycle 52 \
      --train_epochs 30 \
      --patience 5 \
      --dropout 0.5 \
      --num_seasonal_components 4 \
      --max_season_length 52 \
      --trend_length 104 \
      --hidden_dim 128 \
      --hidden_dim_mask 128 \
      --d_model 512 \
      --itr 1 --learning_rate 0.0001
done
done


seq_len=96
for pred_len in 60
do
for random_seed in 2024
do
    python -u run.py \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 7 \
      --cycle 24 \
      --train_epochs 30 \
      --patience 5 \
      --dropout 0.5 \
      --num_seasonal_components 4 \
      --max_season_length 24 \
      --trend_length 720 \
      --hidden_dim 64 \
      --hidden_dim_mask 64 \
      --d_model 1024 \
      --itr 1 --batch_size 256 --learning_rate 0.001 --random_seed $random_seed
done
done


