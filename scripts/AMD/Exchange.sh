

for pred_len in 96 192 336 720
do
  python -u main.py \

    --n_block 1 \
    --alpha 0.0 \
    --mix_layer_num 3 \
    --mix_layer_scale 2 \
    --patch 4 \
    --norm True \
    --layernorm True \
    --dropout 0.1 \
    --train_epochs 10 \
    --batch_size 512 \
    --learning_rate 0.0003 
done
