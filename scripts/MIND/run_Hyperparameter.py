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
model_name = "ZWF_final_v1"
model_id_name = "6-9-Hyperparameter"

batch_size_short = 8

special_args_init = {
    "gpu": 0,
    "batch_size": 256,
    "use_miss": 1,
    # "is_training": 0,
}

# -----------------------------
# 2. 进度追踪系统配置
# -----------------------------
PROGRESS_FILE = "training_progress_hyperparameter.json"

progress = load_progress(PROGRESS_FILE)
current_dir = Path.cwd()
run_dir = current_dir.parents[1]

base_datasets = ["ETTh1", "NN5"]
missing_rates = [50]
random_seeds = [2026]
seq_len = 96

# -----------------------------
# 3. 超参数搜索空间
# -----------------------------
def get_hparam_defaults_and_grid(base_dataset, seq_len):
    if base_dataset == "ETTh1":
        defaults = {
            "cycle": 24,
            "num_seasonal_components": 4,
            "max_season_length": 24,
            "trend_length": 720,
        }

        grid = {
            # ETTh1 是 hourly，24 是日周期，168 是周周期
            "cycle": [12, 24, 48, 96, 168],

            # 默认是 4，所以围绕 4 扫
            "num_seasonal_components": [1, 2, 4, 6, 8],

            # 因为默认 cycle=24，所以这里不要小于 24
            "max_season_length": [24, 48, 96, 168],

            # 默认是 720，建议包含默认值
            "trend_length": [96, 192, 336, 720],
        }

    elif base_dataset == "NN5":
        defaults = {
            "cycle": 7,
            "num_seasonal_components": 4,
            "max_season_length": 7,
            "trend_length": 7,
        }

        grid = {
            # NN5 是 daily，5=工作周，7=自然周，30=月级别
            "cycle": [5, 7, 14, 30],

            # 默认是 4
            "num_seasonal_components": [1, 2, 4, 6, 8],

            "max_season_length": [5, 7, 14, 30, 60],

            # 默认是 7，可以看看更长趋势有没有帮助
            "trend_length": [7, 14, 30, 60],
        }

    else:
        raise ValueError(f"Unknown dataset for hyperparameter search: {base_dataset}")

    return defaults, grid


def build_hparam_experiments(base_dataset, seq_len):
    """
    One-factor-at-a-time 超参数实验:
    每次只改变一个超参数，其他保持默认。
    """

    defaults, grid = get_hparam_defaults_and_grid(base_dataset, seq_len)

    experiments = []

    for hp_name, values in grid.items():
        for hp_value in values:
            hp_args = defaults.copy()
            hp_args[hp_name] = hp_value

            # 安全检查：max_season_length 必须至少覆盖 cycle
            if hp_args["max_season_length"] < hp_args["cycle"]:
                hp_args["max_season_length"] = hp_args["cycle"]

            hp_tag = (
                f"{hp_name}{hp_value}"
                f"_cyc{hp_args['cycle']}"
                f"_num_seasonal_components{hp_args['num_seasonal_components']}"
                f"_max_season_length{hp_args['max_season_length']}"
                f"_trend_length{hp_args['trend_length']}"
            )

            experiments.append({
                "hp_name": hp_name,
                "hp_value": hp_value,
                "hp_tag": hp_tag,
                "hp_args": hp_args,
            })

    return experiments


# -----------------------------
# 4. 自动化多重循环
# -----------------------------
total_tasks = 0

for base_dataset in base_datasets:
    hparam_experiments = build_hparam_experiments(base_dataset, seq_len)
    # pred_lens = get_pred_lens(base_dataset)
    # pred_lens = [96] if base_dataset == "ETTh1" else [24]
    pred_lens = [192, 336, 720] if base_dataset == "ETTh1" else [36, 48, 60]

    total_tasks += (
        len(missing_rates)
        * len(pred_lens)
        * len(random_seeds)
        * len(hparam_experiments)
    )

print(f"预计总实验数: {total_tasks}")


for base_dataset in base_datasets:
    print(f"\n==============================================")
    print(f"📊 开始处理数据集: {base_dataset}")
    print(f"==============================================")

    # pred_lens = get_pred_lens(base_dataset)
    # pred_lens = [96] if base_dataset == "ETTh1" else [24]
    pred_lens = [192, 336, 720] if base_dataset == "ETTh1" else [36, 48, 60]
    hparam_experiments = build_hparam_experiments(base_dataset, seq_len)

    for missing_rate in missing_rates:
        for pred_len in pred_lens:
            for random_seed in random_seeds:
                for hp_exp in hparam_experiments:

                    hp_tag = hp_exp["hp_tag"]
                    hp_args = hp_exp["hp_args"]

                    # 每个实验都重新 copy，避免前一个实验污染后一个实验
                    special_args = special_args_init.copy()

                    # 小数据集 batch size 用 8
                    if base_dataset in ["NN5"]:
                        special_args["batch_size"] = batch_size_short

                    # 加入当前超参数
                    special_args.update(hp_args)

                    # 为了避免结果目录覆盖，把超参数 tag 加进 model_id_name
                    run_model_id_name = f"{model_id_name}_{hp_tag}"

                    # 当前实验唯一 ID
                    task_id = (
                        f"{run_model_id_name}"
                        f"_{base_dataset}"
                        f"_mr{missing_rate}"
                        f"_pl{pred_len}"
                        f"_seed{random_seed}"
                    )

                    # 已完成则跳过
                    if (
                        progress.get(task_id) == "Success"
                        and "Overhead" not in model_id_name
                        and special_args.get("is_training") != 0
                    ):
                        print(f"⏭️  [已完成，跳过] {task_id}")
                        continue

                    cmd = get_cmd(
                        base_dataset=base_dataset,
                        missing_rate=missing_rate,
                        pred_len=pred_len,
                        random_seed=random_seed,
                        special_args=special_args,
                        model_name=model_name,
                        model_id_name=run_model_id_name,
                        seq_len=seq_len,
                    )

                    print(f"\n🚀 Running: {' '.join(cmd)}")
                    print(f"🔧 Hyperparams: {hp_args}")
                    print(f"🆔 Task ID: {task_id}\n")

                    try:
                        result = subprocess.run(cmd, cwd=run_dir)

                        if result.returncode == 0:
                            progress[task_id] = "Success"
                            print(f"✅ [成功] {task_id}")
                        else:
                            progress[task_id] = "Failed"
                            print(f"❌ [失败退出, 错误码 {result.returncode}] {task_id}")

                    except KeyboardInterrupt:
                        print("\n🛑 [强制停止] 用户按下了 Ctrl+C，调度终止。")
                        save_progress(progress, PROGRESS_FILE)
                        sys.exit(0)

                    except Exception as e:
                        progress[task_id] = "Failed"
                        print(f"⚠️ [系统执行错误] {task_id}: {str(e)}")

                    save_progress(progress, PROGRESS_FILE)
                    time.sleep(1)

print("\n🎉 所有超参数实验调度结束！您可以打开 training_progress_hyperparameter.json 查看具体结果。")