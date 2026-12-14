import subprocess
from pathlib import Path
import sys
import os
import json
import time
sys.path.append("..") 
from cmd_builder import get_cmd, init_cmd, load_progress, save_progress, get_pred_lens


# -----------------------------
# 1. 核心运行配置
# -----------------------------
model_name = "MMPD"
model_id_name ="5-28-MMPD"# "5-28-MMPD-Overhead"

# 💡 特有参数字典
batch_size_short = 8
special_args_init = {
    # "batch_size": 256,
    "batch_size": 64,
    "train_epochs":20,
    "is_training":0,
}

# -----------------------------
# 2. 进度追踪系统配置
# -----------------------------
# 用一个 json 文件作为进度数据库
PROGRESS_FILE = "training_progress.json"

progress = load_progress(PROGRESS_FILE)
current_dir = Path.cwd()
run_dir = current_dir.parents[1]

base_datasets, missing_rates, seq_len, random_seeds,short_length_data = init_cmd()

base_datasets =['ZafNoo']# ['ETTh1']'CzeLan',
missing_rates = [50]
# -----------------------------
# 3. 自动化多重循环
# -----------------------------
for base_dataset in base_datasets:
    print(f"\n==============================================")
    print(f"📊 开始处理数据集: {base_dataset}")
    print(f"==============================================")
    for missing_rate in missing_rates:
            
        # pred_lens = get_pred_lens(base_dataset)
        # pred_lens = [720, 336, 192, 96]
        pred_lens = [720, 192]
        for pred_len in pred_lens:
            for random_seed in random_seeds:
                special_args = special_args_init.copy()  # 每次循环都从初始值开始，避免前一个实验的修改影响后续实验
                special_args['batch_size'] = batch_size_short if base_dataset in short_length_data else special_args_init['batch_size']
                if base_dataset in ['electricity','traffic']:
                    special_args['batch_size'] = 2
                    if base_dataset == 'electricity' and pred_len == 720:
                        special_args['batch_size'] = 1
                        print(f"⚠️  注意：{base_dataset} 的预测长度 {pred_len} 过长，已自动调整 batch_size 为 1 以适应内存限制。")
                if base_dataset == "Wike2000" and pred_len == 60:
                    special_args['batch_size'] = 2
                    print(f"⚠️  注意：{base_dataset} 的预测长度 {pred_len} 过长，已自动调整 batch_size 为 2 以适应内存限制。")
                
                # -----------------------------
                # ✨ 新增：检查该实验是否已经跑过
                # -----------------------------
                # 定义这个实验独一无二的名字，用来在字典里查找
                task_id = f"{model_id_name}_{base_dataset}_mr{missing_rate}_pl{pred_len}_seed{random_seed}"
                
                # 如果这个任务存在，且状态是 Success，直接跳过！
                if (progress.get(task_id) == "Success" and "Overhead" not in model_id_name) and special_args.get('is_training') != 0:
                    print(f"⏭️  [已完成，跳过] {task_id}")
                    continue

                cmd = get_cmd(
                    base_dataset=base_dataset,
                    missing_rate=missing_rate,
                    pred_len=pred_len,
                    random_seed=random_seed,
                    special_args=special_args,
                    model_name=model_name,
                    model_id_name=model_id_name,
                    seq_len=seq_len,
                )
                
                print(f"🚀 Running: {' '.join(cmd)}\n")
                
                # 执行并捕获状态
                try:
                    # 注意这里还是 cwd=run_dir，保持你原来的路径设定不变
                    result = subprocess.run(cmd, cwd=run_dir)
                    
                    if result.returncode == 0:
                        progress[task_id] = "Success"
                        print(f"✅ [成功] {task_id}")
                    else:
                        progress[task_id] = "Failed"
                        print(f"❌ [失败退出, 错误码 {result.returncode}] {task_id}")
                        
                except KeyboardInterrupt:
                    print("\n🛑 [强制停止] 用户按下了 Ctrl+C，调度终止。")
                    # 保存后立刻退出整个 python 脚本
                    save_progress(progress,PROGRESS_FILE)
                    sys.exit(0)
                except Exception as e:
                    progress[task_id] = "Failed"
                    print(f"⚠️ [系统执行错误] {task_id}: {str(e)}")


                save_progress(progress,PROGRESS_FILE)
                time.sleep(1)

print("\n🎉 所有实验调度结束！您可以打开 training_progress.json 查看具体结果。")