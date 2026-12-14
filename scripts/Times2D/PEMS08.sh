for pred_len in 96 192 336 720 24 36 48 60
do
  python -u run.py \
    --task_name long_term_forecast \
    --e_layers 3 \
    --n_heads 4 \
    --d_model 8 \
    --d_ff 8 \
    --dropout 0.5 \
    --fc_dropout 0.25 \
    --patch_len 48 32 16 6 3 \
    --des Exp \
    --top_k 5 \
    --itr 1 \
    --learning_rate 0.0001 \
  done
done