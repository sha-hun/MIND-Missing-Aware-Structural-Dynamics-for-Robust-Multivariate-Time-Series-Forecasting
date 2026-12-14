export CUDA_VISIBLE_DEVICES=7

model_name=SEED

# 96
seq_len=96

for pred_len in 96 192 336 720  12 24 36 48 60
do
  python -u run.py \
    --task_name long_term_forecast \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --label_len 48 \
    --pred_len $pred_len \
    --e_layers 2 \
    --d_layers 1 \
    --factor 3 \
    --patch_len 48 \
    --des 'Exp' \
    --d_model 32 \
    --d_ff 64 \
    --dropout 0.3 \
    --learning_rate 0.0005 \
    --itr 1
done

