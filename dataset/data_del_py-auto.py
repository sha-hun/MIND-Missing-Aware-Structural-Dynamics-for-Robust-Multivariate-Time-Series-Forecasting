import json
import os
import copy
import numpy as np
import pandas as pd
from pygrinder import (
    mnar_t,
    mnar_nonuniform,
    mcar,
    seq_missing,
    block_missing,
    calc_missing_rate,
)
import matplotlib.pyplot as plt

# ==============================================================================
# 1. 核心安全二分查找函数
# ==============================================================================
def safe_binary_search(func, X_input, target_step_rate, param_name, search_range, is_tuple_out=False, **fixed_kwargs):
    """
    鲁棒的二分查找器：确保在各步骤串联时，如果基础缺失率已经达标，则赋予极小值，防止底层溢出。
    """
    base_rate = calc_missing_rate(X_input)
    
    # 如果上一步传过来的数据缺失率已经超过了当前步骤的目标，直接返回下限参数
    if base_rate >= target_step_rate:
        kwargs = fixed_kwargs.copy()
        kwargs[param_name] = search_range[0]
        X_out = func(copy.deepcopy(X_input), **kwargs)
        if is_tuple_out: X_out = X_out[0]
        return search_range[0], X_out

    low, high = search_range
    best_param = low
    best_X = copy.deepcopy(X_input)

    for _ in range(15):  # 15次迭代足以精确到万分位
        mid = (low + high) / 2
        kwargs = fixed_kwargs.copy()
        kwargs[param_name] = mid
        
        try:
            X_test = copy.deepcopy(X_input)
            out = func(X_test, **kwargs)
            X_out = out[0] if is_tuple_out else out
            current_rate = calc_missing_rate(X_out)
            
            # 容差设为 0.05%
            if abs(current_rate - target_step_rate) < 0.0005:
                return mid, X_out
            elif current_rate < target_step_rate:
                low = mid  # 缺失率不够，上移参数
            else:
                high = mid # 缺失率超了，下移参数
                best_param = mid
                best_X = X_out
        except Exception:
            # 如果底层库抛出异常或 hit_rate 溢出，强行收缩上界
            high = mid

    return best_param, best_X

# ==============================================================================
# 2. 自动化顺序寻参主函数
# ==============================================================================
def tune_and_save_missing_params(X_original, dataset_name, target_rate_percent, json_path="missing_params.json"):
    """
    按照步骤 2-6 的顺序进行二分寻参，并将参数保存为指定的 JSON 格式。
    :param target_rate_percent: 传入整数，如 5 或 20
    """
    target_total_rate = target_rate_percent / 100.0
    print(f"\n🚀 开始为 [{dataset_name}] 寻参，目标总缺失率: {target_rate_percent}% ...")

    # 均分5个步骤的累计目标缺失率
    step_targets = [
        target_total_rate * 0.2,  # 步骤2: MNAR_T
        target_total_rate * 0.4,  # 步骤3: MNAR_Nonuniform
        target_total_rate * 0.6,  # 步骤4: MCAR
        target_total_rate * 0.8,  # 步骤5: Seq_Missing
        target_total_rate * 1.0   # 步骤6: Block_Missing
    ]

    _, seq_len, num_features = X_original.shape
    
    # 💡 动态安全策略：保护小数据集不崩盘
    safe_cycle = min(168, max(2, seq_len // 2))
    safe_pos = safe_cycle // 2
    safe_seq_len = min(8, max(1, seq_len // 5))
    safe_block_len = min(5, max(1, seq_len // 5))
    safe_block_width = min(3, num_features) # 绝对不能超过实际特征数！

    X_current = copy.deepcopy(X_original)
    
    # ---- 步骤 2: MNAR_T ----
    mnar_t_scale, X_current = safe_binary_search(
        mnar_t, X_current, step_targets[0], param_name="scale", search_range=(1e-5, 2.0),
        cycle=safe_cycle, pos=safe_pos
    )

    # ---- 步骤 3: MNAR_Nonuniform ----
    mnar_nonuniform_p, X_current = safe_binary_search(
        mnar_nonuniform, X_current, step_targets[1], param_name="p", search_range=(1e-5, 0.5),
        is_tuple_out=True, increase_factor=0.6
    )

    # ---- 步骤 4: MCAR ----
    mcar_p, X_current = safe_binary_search(
        mcar, X_current, step_targets[2], param_name="p", search_range=(1e-5, 0.5)
    )

    # ---- 步骤 5: Seq_Missing ----
    seq_missing_p, X_current = safe_binary_search(
        seq_missing, X_current, step_targets[3], param_name="p", search_range=(1e-5, 0.5),
        seq_len=safe_seq_len
    )

    # ---- 步骤 6: Block_Missing ----
    block_missing_factor, X_current = safe_binary_search(
        block_missing, X_current, step_targets[4], param_name="factor", search_range=(1e-5, 0.2),
        block_width=safe_block_width, block_len=safe_block_len
    )

    # 组装为你指定的字典格式
    config_dict = {
        "mnar_x_offset": 1.5, # 预留默认值
        "mnar_t_cycle": int(safe_cycle),
        "mnar_t_pos": int(safe_pos),
        "mnar_t_scale": round(float(mnar_t_scale), 6),
        "mnar_nonuniform_p": round(float(mnar_nonuniform_p), 6),
        "mnar_nonuniform_increase_factor": 0.6,
        "mcar_p": round(float(mcar_p), 6),
        "seq_missing_p": round(float(seq_missing_p), 6),
        "seq_missing_seq_len": int(safe_seq_len),
        "block_missing_factor": round(float(block_missing_factor), 6),
        "block_missing_block_width": int(safe_block_width),
        "block_missing_block_len": int(safe_block_len)
    }

    # 实际达到的总缺失率
    final_rate = calc_missing_rate(X_current)
    print(f"📊 寻参完成 -> 实际总缺失率: {final_rate*100:.2f}%")

    # ==============================================================================
    # 3. 自动读取并增量更新保存到 JSON 文件
    # ==============================================================================
    config_key = f"{dataset_name}_missing_{target_rate_percent}"
    
    if os.path.exists(json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            try:
                all_configs = json.load(f)
            except json.JSONDecodeError:
                all_configs = {}
    else:
        all_configs = {}

    # 更新或插入当前数据集的配置
    all_configs[config_key] = config_dict

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_configs, f, indent=4, ensure_ascii=False)
        
    print(f"💾 成功将参数追加保存至 [{json_path}] -> Key: {config_key}")
    return config_dict

def plot_missing_pattern(X, title, step_num):
    global draw_missing_pattern
    if not draw_missing_pattern:
        return
    """绘制缺失模式"""
    X_2d = X.reshape(X.shape[1], X.shape[2])
    missing_mask = np.isnan(X_2d).astype(int)
    
    # 转置，使特征在x轴，时间在y轴
    missing_mask = missing_mask.T
    
    fig, ax = plt.subplots(figsize=(14, 6))
    im = ax.imshow(missing_mask, cmap='gray', aspect='auto', interpolation='nearest')
    
    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('Feature', fontsize=12)
    ax.set_title(f'{title}\nblack=missing, white=observed', fontsize=14)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('missing_flag', fontsize=12)
    
    plt.tight_layout()
    # plt.savefig(f'step_{step_num}_missing_pattern.png', dpi=100, bbox_inches='tight')
    plt.show()


draw_missing_pattern = False
#["FRED-MD","Covid-19","NASDAQ","NN5","NYSE","Wike2000" , "national_illness","exchange_rate", "ETTh1","ETTh2","ETTm1","ETTm2","weather","electricity","PEMS08" ]
dataset_name_list =['CzeLan','ZafNoo']   # ["ETTh1"]
# target_rate_list =  [20,30,40,60,70,80]  #[5, 10, 20, 30, 50, 80] 
target_rate_list = [50]
target_col_name = []  # 选择OT列作为缺失目标列

for dataset_name in dataset_name_list:
    for target_rate in target_rate_list:
        df = pd.read_csv(f'{dataset_name}.csv')
        # print(df.head())

        data_date_col = df['date']

        if target_col_name:  # 非空
            data_target_col = df[target_col_name]  # 返回 DataFrame
        else:  # 为空
            data_target_col = pd.DataFrame()
        data_feature_cols = df.drop(columns=['date'] + target_col_name) 

        # 转成numpy数组，以适应后续处理和模型输入
        data = data_feature_cols.copy().values.astype(np.float32)
        X_mixed = data.reshape(1, data.shape[0], data.shape[1])

        
        # 一键二分寻参并保存到 JSON
        # 读取missing_params.json有就直接使用

        
        with open("missing_params.json", 'r', encoding='utf-8') as f:
            all_configs = json.load(f)
        config_key = f"{dataset_name}_missing_{target_rate}"
        if config_key in all_configs:
            print(f"✅ 已找到配置 -> [{config_key}]，将直接使用该配置进行缺失处理。")
            missing_params = all_configs[config_key]
        else:
            missing_params = tune_and_save_missing_params(
                X_original=X_mixed, 
                dataset_name=dataset_name, 
                target_rate_percent=target_rate,
                json_path="missing_params.json"
            )
        
        # 拿到生成的参数字典后，后面就可以无缝执行你原有的步骤 2 到 6 的打孔和画图逻辑了！
        # X_mixed = mnar_t(X_mixed, cycle=missing_params["mnar_t_cycle"], ...)

        # 2. MNAR_T缺失 - 周期性缺失，缺失性由强度函数 f(t) = exp(scale*torch.sin(cycle*t + pos)) 生成
        X_mixed = mnar_t(X_mixed, cycle=missing_params["mnar_t_cycle"], pos=missing_params["mnar_t_pos"], scale=missing_params["mnar_t_scale"])
        current_rate = calc_missing_rate(X_mixed)
        print(f"步骤2 - MNAR_T后缺失率: {100 * current_rate:.4f} %")
        plot_missing_pattern(X_mixed, f"step2 - MNAR_T (missing_rate: {100*current_rate:.2f}%)", 2)

        # 3. MNAR_Nonuniform缺失
        X_mixed_result = mnar_nonuniform(X_mixed, p=missing_params["mnar_nonuniform_p"], 
                                        increase_factor=missing_params["mnar_nonuniform_increase_factor"])
        X_mixed = X_mixed_result[0]
        current_rate = calc_missing_rate(X_mixed)
        print(f"步骤3 - MNAR_Nonuniform后缺失率: {100 * current_rate:.4f} %")
        plot_missing_pattern(X_mixed, f"step3 - MNAR_Nonuniform (missing_rate: {100*current_rate:.2f}%)", 3)

        # 4. MCAR缺失 - 完全随机缺失,每个值以p概率独立缺失
        X_mixed = mcar(X_mixed, p=missing_params["mcar_p"])
        current_rate = calc_missing_rate(X_mixed)
        print(f"步骤4 - MCAR后缺失率: {100 * current_rate:.4f} %")
        plot_missing_pattern(X_mixed, f"step4 - MCAR (missing_rate: {100*current_rate:.2f}%)", 4)

        # 5. Seq_Missing缺失 - 序列缺失（每个时间步以p概率开始一个长度为seq_len的缺失序列）
        X_mixed = seq_missing(X_mixed, p=missing_params["seq_missing_p"], seq_len=missing_params["seq_missing_seq_len"])
        current_rate = calc_missing_rate(X_mixed)
        print(f"步骤5 - Seq_Missing后缺失率: {100 * current_rate:.4f} %")
        plot_missing_pattern(X_mixed, f"step5 - Seq_Missing (missing_rate: {100*current_rate:.2f}%)", 5)

        # 6. Block_Missing缺失 - 块缺失（每个时间步以factor概率开始一个宽度为block_width、长度为block_len的缺失块）
        X_mixed = block_missing(X_mixed, factor=missing_params["block_missing_factor"], 
                                block_width=missing_params["block_missing_block_width"], block_len=missing_params["block_missing_block_len"])
        current_rate = calc_missing_rate(X_mixed)
        print(f"步骤6 - Block_Missing后缺失率: {100 * current_rate:.4f} %")
        plot_missing_pattern(X_mixed, f"step6 - Block_Missing (missing_rate: {100*current_rate:.2f}%)", 6)

        # 转换回2D
        X_mixed = X_mixed.reshape(data_feature_cols.shape)

        missing_data = pd.DataFrame(X_mixed.copy())  # 这是最终的缺失数据
        missing_data.columns = [col + '_miss' for col in data_feature_cols.columns.tolist()]  # 特征列都加_miss
        # print(missing_data.columns.tolist())

        # 加回时间列与目标列
        def to_2d_col(arr):
            """将一维或二维数组统一成二维矩阵"""
            arr = np.asarray(arr)
            if arr.ndim == 1:
                return arr.reshape(-1, 1)  # (N,) -> (N,1)
            return arr  # 已经是二维 (N,k) 直接返回

        df_date = pd.DataFrame(to_2d_col(data_date_col), columns=['date'])
        df_target = pd.DataFrame(to_2d_col(data_target_col), columns=data_target_col.columns if hasattr(data_target_col, 'columns') else [target_col_name])

        # 拼接成最终矩阵: 时间 + 原始特征 + miss特征 + 目标
        missing_data = pd.concat([df_date, data_feature_cols,missing_data, df_target], axis=1)


        # 增加t_idx, t_dif, mask列
        missing_data['t_idx'] = np.arange(len(df))

        for col in missing_data.columns:
            # 如果以_miss结尾
            if col.endswith("_miss"):
                col_name = col.replace("_miss", "")  # 原始列名
                # mask：1=有值，0=缺失
                mask = missing_data[col].notna().astype(int)
                missing_data[f'mask_{col_name}'] = mask

                # 上一次观测时间
                last_valid_t = missing_data['t_idx'].where(mask == 1).ffill()

                # 时间间隔
                t_dif = missing_data['t_idx'] - last_valid_t

                # ⭐ 关键：缺失位置才累加，有值位置必须是0
                t_dif = t_dif.where(mask == 0, 0)

                missing_data[f't_dif_{col_name}'] = t_dif


        # 调整列顺序，确保 date 在第一列，t_idx 在第二列，其他列按照 data_feature_cols 的顺序排列，先是原始数据，再是miss，再是mask，最后是t_dif, data_target_col最后面
        init_feature_name =  [col for col in data_feature_cols.columns.tolist()] 
        ordered_cols = ['date','t_idx'] + [col for col in init_feature_name] + [col + '_miss' for col in init_feature_name] + [f'mask_{col}' for col in init_feature_name] + \
                        [f't_dif_{col}' for col in init_feature_name]  + data_target_col.columns.tolist()
        final_data = missing_data[ordered_cols]
        print("final",final_data.columns.tolist())
        # 对缺失值进行0填充


        # 查看列名为_miss的总缺失率
        final_data_miss_cols = [col for col in final_data.columns if col.endswith('_miss')]
        total_missing = final_data[final_data_miss_cols].isnull().sum().sum()
        total_cells = len(final_data) * len(final_data_miss_cols)
        overall_rate = (total_missing / total_cells) * 100
        print(f"📄 {dataset_name}_missing_{target_rate} -> 总缺失率: {overall_rate:.2f}%")

        final_data.fillna(0, inplace=True)

        final_data.to_csv(f"{dataset_name}_missing_{target_rate}.csv", index=False)

