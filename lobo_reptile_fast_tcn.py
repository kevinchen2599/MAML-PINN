# ============================================
# lobo_reptile_fast_tcn.py
# 快速版 LOBO + Reptile（仅 TCN），用于验证误差改进
# - 默认仅运行 TCN 模型
# - 预设更小的 epoch / 批次规模，加速实验
# ============================================

import argparse
import os

import pandas as pd
import torch

from lobo_reptile_v6_anil_pretrain import run as reptile_run
from lobo_reptile_v6_anil_pretrain import ensure_dir, set_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="快速版 Reptile (TCN) 实验脚本，默认启用 Fast Mode。")

    # 数据路径与输出
    parser.add_argument("--xjtu_data", type=str, default=r"C:\\Users\\陈星宇\\Desktop\\project\\测试数据集\\XJTU data")
    parser.add_argument("--tju_data", type=str, default=r"C:\\Users\\陈星宇\\Desktop\\project\\测试数据集\\TJU data")
    parser.add_argument("--mit_data", type=str, default=r"C:\\Users\\陈星宇\\Desktop\\project\\测试数据集\\MIT data\\2018-04-12")
    parser.add_argument("--save_folder", type=str, default=r"C:\\Users\\陈星宇\\Desktop\\project\\results\\exp3_lobo_reptile_fast")

    # 公共随机种子
    parser.add_argument("--seed", type=int, default=42)

    # 模型结构（仅 TCN 有效，但保留常用参数方便对齐）
    parser.add_argument("--seq_len", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--tcn_channels", type=int, default=64)
    parser.add_argument("--tcn_levels", type=int, default=3)

    # 训练超参
    parser.add_argument("--batch_size", type=int, default=192)
    parser.add_argument("--use_huber", action="store_true", default=True)
    parser.add_argument("--huber_delta", type=float, default=0.1)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--amp_dtype", type=str, default="bf16", choices=["fp16", "bf16"],
                        help="AMP 精度类型，默认 bfloat16（若设备支持）")
    parser.add_argument("--feature_clip", type=float, default=6.0,
                        help="标准化后特征裁剪阈值，0 表示不裁剪")

    # Reptile 外环（缩小默认值以加速）
    parser.add_argument("--meta_epochs", type=int, default=60)
    parser.add_argument("--tasks_per_batch", type=int, default=4)
    parser.add_argument("--meta_lr", type=float, default=2e-4)

    # 内环（固定 full 以充分更新 TCN）
    parser.add_argument("--inner_mode", type=str, default="full", choices=["anil", "full", "ridge"])
    parser.add_argument("--inner_steps", type=int, default=20)
    parser.add_argument("--inner_lr", type=float, default=3e-3)
    parser.add_argument("--ridge_alpha", type=float, default=1.0)

    # 支持 / 查询划分（聚焦小样本）
    parser.add_argument("--support_fracs", type=str, default="0.1,0.3,0.5")
    parser.add_argument("--support_mode", type=str, default="uniform", choices=["uniform", "prefix", "hybrid"])
    parser.add_argument("--query_frac", type=float, default=0.2)
    parser.add_argument("--soh_lo", type=float, default=0.5)
    parser.add_argument("--soh_hi", type=float, default=1.05)

    # 预训练与数据截断（设置更紧凑的默认值）
    parser.add_argument("--pretrain_epochs", type=int, default=12)
    parser.add_argument("--pretrain_lr", type=float, default=1e-3)
    parser.add_argument("--pretrain_batch", type=int, default=192)
    parser.add_argument("--max_task_windows", type=int, default=4096,
                        help="限制每个任务的窗口数量，加快实验")
    parser.add_argument("--max_support_windows", type=int, default=512)
    parser.add_argument("--max_query_windows", type=int, default=2048)
    parser.add_argument("--max_pretrain_windows", type=int, default=4096)
    parser.add_argument(
        "--cache_windows",
        action="store_true",
        default=False,
        help="与完整版脚本兼容的占位标志，无实际作用",
    )

    # 物理项保持关闭（默认 0）
    parser.add_argument("--lambda_phy", type=float, default=0.0)
    parser.add_argument("--phy_warmup", action="store_true", default=False)
    parser.add_argument("--phy_fd", action="store_true", default=True)

    # 日志
    parser.add_argument("--log_every", type=int, default=5)
    parser.add_argument("--log_query_breakdown", action="store_true", default=False)

    # 快速模式（默认开启，可通过 --no_fast_mode 关闭）
    parser.add_argument("--fast_mode", action="store_true", default=True,
                        help="开启快速模式（默认开启）")
    parser.add_argument("--no_fast_mode", dest="fast_mode", action="store_false",
                        help="关闭快速模式并使用完整训练规模")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # 固定仅运行 TCN
    args.models = "TCN"
    args.inner_mode = args.inner_mode.lower()
    args.amp_dtype = args.amp_dtype.lower()
    if args.feature_clip < 0:
        args.feature_clip = 0.0

    set_seed(args.seed)
    ensure_dir(args.save_folder)

    results_path = os.path.join(args.save_folder, "lobo_reptile_results_v6.csv")
    prev_rows = 0
    if os.path.exists(results_path):
        try:
            prev_df = pd.read_csv(results_path)
            prev_rows = len(prev_df)
        except Exception:
            prev_rows = 0

    # 快速模式下进一步限制规模（沿用主脚本逻辑）
    if args.fast_mode:
        args.pretrain_epochs = min(args.pretrain_epochs, 10)
        args.meta_epochs = min(args.meta_epochs, 40)
        args.tasks_per_batch = min(args.tasks_per_batch, 4)
        args.inner_steps = min(args.inner_steps, 16)
        args.batch_size = min(args.batch_size, 160)
        args.pretrain_batch = min(args.pretrain_batch, 160)
        if args.max_task_windows <= 0:
            args.max_task_windows = 4096
        if args.max_pretrain_windows <= 0:
            args.max_pretrain_windows = 4096
        if args.max_support_windows <= 0:
            args.max_support_windows = 512
        if args.max_query_windows <= 0:
            args.max_query_windows = 2048

    if args.fast_mode and torch.cuda.is_available():
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

    reptile_run(args)

    if os.path.exists(results_path):
        try:
            df = pd.read_csv(results_path)
            if prev_rows > 0:
                df = df.iloc[prev_rows:]
            df = df[df.get("model", "").str.upper() == "TCN"]
            if df.empty:
                print("[INFO] 本次运行未生成新的 TCN 结果，无法计算平均误差。")
            else:
                mae_mean = df["mae"].mean()
                rmse_mean = df["rmse"].mean()
                mape_mean = df["mape"].mean()
                print("\n[SUMMARY] Fast TCN 平均误差 (新结果)")
                print(f"   MAE : {mae_mean:.4f}")
                print(f"   RMSE: {rmse_mean:.4f}")
                print(f"   MAPE: {mape_mean:.2f}%")
        except Exception as e:
            print(f"[WARN] 读取结果文件失败，无法计算平均误差：{e}")
    else:
        print("[WARN] 未找到结果文件，无法计算平均误差。")


if __name__ == "__main__":
    main()
