seq_len=96
for pred_len in 96 192 336 720 12 24 36 48 60
do
for random_seed in 2024
do
    python -u run.py \
      --features M \
      --enc_in 7 \
      --patience 5 \
      --itr 1 --batch_size 256 --learning_rate 0.001 --random_seed $random_seed
done
done
