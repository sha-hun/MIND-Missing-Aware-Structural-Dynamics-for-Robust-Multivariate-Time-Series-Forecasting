import logging
import os

def get_logger(args):
    """
    根据 args 配置 logger，自动生成日志文件路径。
    """
    # 构建目录
    log_dir = os.path.join("result_log", args.model, args.data)
    os.makedirs(log_dir, exist_ok=True)

    # 构建日志文件名
    log_file_name = '{}_{}_{}_ft{}_sl{}_pl{}_cycle{}_seed{}'.format(
    args.model_id,
    args.model,
    args.data,
    args.features,
    args.seq_len,
    args.pred_len,
    args.cycle,
    args.fix_seed)
    log_file_name = f"{log_file_name}.txt"
    log_file = os.path.join(log_dir, log_file_name)  # 完整文件路径
    if not os.path.exists(log_file):
        with open(log_file, 'w', encoding='utf-8') as f:
            pass

    # 创建 logger
    logger = logging.getLogger(f"logger_{args.logger_uique_id}")
    logger.setLevel(logging.INFO)

    # 防止重复添加 Handler
    if not logger.handlers:
        # 文件输出 handler
        fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
        fh.setLevel(logging.INFO)

        # 控制台输出 handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)

        # formatter
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)

        logger.addHandler(fh)
        logger.addHandler(ch)

    return logger


def get_overhead_logger(args):
    """
    配置专门用于记录算力/显存开销 (Overhead) 的 logger。
    自动将实验条件 (data, missing_rate, pl) 注入到每条日志中。
    """
    # 1. 构建目录：重定向到 overhead_log
    log_dir = "overhead_log"
    os.makedirs(log_dir, exist_ok=True)

    # 2. 构建日志文件名：直接使用模型名
    log_file_name = f"{args.model}.txt"
    log_file = os.path.join(log_dir, log_file_name)
    
    if not os.path.exists(log_file):
        with open(log_file, 'w', encoding='utf-8') as f:
            pass

    # 3. 创建 logger (加上 overhead 前缀，防止与常规 result logger 串台)
    # 使用 getattr 容错，防止 args 中没有 logger_unique_id 报错
    unique_id = getattr(args, 'logger_unique_id', 'default')
    logger = logging.getLogger(f"overhead_logger_{unique_id}_{args.model}")
    logger.setLevel(logging.INFO)

    # 4. 防止重复添加 Handler
    if not logger.handlers:
        # 文件输出 handler
        fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
        fh.setLevel(logging.INFO)

        # 控制台输出 handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        # 格式设计：时间 - [数据集 | MR:缺失率 | PL:预测长度] - 级别 - 信息
        custom_format = f'%(asctime)s - [{args.data} | PL:{args.pred_len}] - %(levelname)s - %(message)s'
        formatter = logging.Formatter(custom_format)
        
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)

        logger.addHandler(fh)
        logger.addHandler(ch)
        
        # (可选) 每次初始化 logger 时打一条虚线，方便在同一个大文件里区分不同的运行批次
        # logger.info("-" * 40 + " New Overhead Test " + "-" * 40)

    return logger