seq_len=96
for pred_len in 96 192 336 720 12 24 36 48 60
do
for random_seed in 2024
do
    python -u run.py \

    --e_layers 2 \
    --d_layers 1 \
    --d_model 256 \
    --d_ff 512 \
    --hidden_size 128 \
    --freq "h" \
    --factor 1 \
    --n_heads 4 \
    --seg_len 6 \
    --win_size 2 \
    --activation "gelu"\
    --output_attention 0 \
    --patch_len 32 \
    --stride 8 \
    --period_len 4 \
    --dropout 0.2 \
    --fc_dropout 0.2\
    --moving_avg 25\
    --lradj "type3"\
    --lr 0.02\
    --num_epochs 20\
    --train_epochs 20\
    --loss "huber"\
    --num_experts 4\
    --noisy_gating 1\
    --k  1\
    --CI 1\
    --parallel_strategy "DP"
done
done


