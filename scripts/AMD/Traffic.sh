

seq_len=512

for pred_len in 96 192 336 720
do
  python -u main.py \

    --n_block 1 \
    --alpha 0.0 \
    --mix_layer_num 3 \
    --mix_layer_scale 2 \
    --patch 16 \
    --norm True \
    --layernorm False \
    --dropout 0.1 \
    --train_epochs 20 \
    --batch_size 32 \
    --learning_rate 0.00008 

done
