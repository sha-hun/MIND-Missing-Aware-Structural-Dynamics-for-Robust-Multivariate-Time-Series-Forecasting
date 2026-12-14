
for pred_len in 96 192 336 720 24 36 48 60
do
  python -u main.py \
    --patch_len 16 \       # 每个 Patch 包含16天的数据
    --stride 8 \           # 步长为8，保证50%的重叠，保留局部语义
      --d_model 16 \   
      --d_ff 64 \            # 通常是 d_model 的 2-4 倍
      --n_heads 4 \          
      --e_layers 2 \         # 2到3层编码器足够了，Wike总共才792天
      --decomposition 0 \    
      --revin 1 \            #
      --individual 0 \       # 让2000个网页共享权重
done
