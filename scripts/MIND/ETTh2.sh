seq_len=96
for pred_len in 96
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
      --trend_length 168 \
      --hidden_dim 32 \
      --hidden_dim_mask 32 \
      --d_model 256 \
      --itr 1 --batch_size 256 --learning_rate 0.001 --random_seed $random_seed
done
done

seq_len=96
for pred_len in 192 # mse:0.18720737099647522, mae:0.30938413739204407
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
      --trend_length 168 \
      --hidden_dim 64 \
      --hidden_dim_mask 64 \
      --d_model 256 \
      --itr 1 --batch_size 256 --learning_rate 0.001 --random_seed $random_seed
done
done

seq_len=96
for pred_len in 336 720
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
      --trend_length 168 \
      --hidden_dim 64 \
      --hidden_dim_mask 64 \
      --d_model 512 \
      --itr 1 --batch_size 256 --learning_rate 0.001 --random_seed $random_seed
done
done

# mse:0.20591798424720764, mae:0.3276926875114441

# mse:0.27624714374542236, mae:0.38778457045555115