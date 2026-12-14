seq_len = 96
for random_seed in 2024
do
    python -u run.py \
      --eval_every_n_steps 7 \
      --input_with_mask True \
      --model_type SAITS \
      --n_groups 3 \
      --n_group_inner_layers 1 \
      --param_sharing_strategy inner_group \
      --d_model 128 \
      --d_inner 256 \
      --n_head 2 \
      --d_k 64 \
      --d_v 64 \
      --dropout 0.1 \
      --diagonal_attention_mask True \
      --MIT True \
      --ORT True \
      --epochs 100 \
      --device cuda \
      --lr 0.001 \
      --reconstruction_loss_weight 1 \
      --imputation_loss_weight 1 \
      --early_stop_patience -1 \
      --optimizer_type adam \
      --weight_decay 0 \
      --max_norm 0 
done