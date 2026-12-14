seq_len=96
for pred_len in 24 # 对应mse:1343.4139404296875, mae:1.0951964855194092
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
      --cycle 30 \
      --train_epochs 30 \
      --patience 5 \
      --dropout 0.5 \
      --num_seasonal_components 4 \
      --max_season_length 30 \
      --trend_length 30 \
      --hidden_dim 2048 \
      --hidden_dim_mask 2048 \
      --d_model 2048 \
      --itr 1 --batch_size 8 --learning_rate 0.001 --random_seed $random_seed
done
done


seq_len=96
for pred_len in 36 48 60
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
      --cycle 7 \
      --train_epochs 30 \
      --patience 5 \
      --dropout 0.5 \
      --num_seasonal_components 4 \
      --max_season_length 30 \
      --trend_length 365 \
      --hidden_dim 64 \
      --hidden_dim_mask 64 \
      --d_model 128 \
      --itr 1 --batch_size 8 --learning_rate 0.001 --random_seed $random_seed
done
done

# mse:1467.6478271484375, mae:1.160383939743042

# mse:1414.2122802734375, mae:1.2112126350402832

# mse:1329.3387451171875, mae:1.301990270614624