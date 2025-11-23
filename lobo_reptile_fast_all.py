# ============================================
# lobo_reptile_fast_all.py
# 快速版 LOBO + Reptile（Transformer / LSTM / TCN）
# - 继承完整版功能但缩短 epoch / 数据规模，加速验证
# - 默认输出每个模型的新结果平均误差
# ============================================

import argparse
import os
from typing import Dict

import pandas as pd
import torch

from lobo_reptile_v6_anil_pretrain import run as reptile_run
from lobo_reptile_v6_anil_pretrain import ensure_dir, set_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="快速版 Reptile 实验脚本（Transformer/LSTM/TCN），默认启用 Fast Mode。"
    )

    # 数据路径与输出
    parser.add_argument("--xjtu_data", type=str,
                        default=r"C:\\Users\\陈星宇\\Desktop\\project\\测试数据集\\XJTU data")
    parser.add_argument("--tju_data", type=str,
                        default=r"C:\\Users\\陈星宇\\Desktop\\project\\测试数据集\\TJU data")
    parser.add_argument("--mit_data", type=str,
                        default=r"C:\\Users\\陈星宇\\Desktop\\project\\测试数据集\\MIT data\\2018-04-12")
    parser.add_argument("--save_folder", type=str,
                        default=r"C:\\Users\\陈星宇\\Desktop\\project\\results\\exp3_lobo_reptile_fast_all")

    # 公共随机种子
    parser.add_argument("--seed", type=int, default=42)

    # 序列超参
    parser.add_argument("--seq_len", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)

    # Transformer 超参
    parser.add_argument("--transformer_d_model", type=int, default=128)
    parser.add_argument("--transformer_nhead", type=int, default=4)
    parser.add_argument("--transformer_layers", type=int, default=3)
    parser.add_argument("--transformer_ffn_dim", type=int, default=256)

    # LSTM 超参
    parser.add_argument("--rnn_hidden", type=int, default=128)
    parser.add_argument("--rnn_layers", type=int, default=2)

    # TCN 超参
    parser.add_argument("--tcn_channels", type=int, default=64)
    parser.add_argument("--tcn_levels", type=int, default=3)

    # 训练通用
    parser.add_argument("--batch_size", type=int, default=192)
    parser.add_argument("--use_huber", action="store_true", default=True)
    parser.add_argument("--huber_delta", type=float, default=0.1)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--amp_dtype", type=str, default="bf16", choices=["fp16", "bf16"],
                        help="AMP 精度类型，默认 bfloat16（若设备支持）")
    parser.add_argument("--feature_clip", type=float, default=6.0,
                        help="标准化后特征裁剪阈值，0 表示不裁剪")

    # Reptile 外环（缩短默认值）
    parser.add_argument("--meta_epochs", type=int, default=60)
    parser.add_argument("--tasks_per_batch", type=int, default=4)
    parser.add_argument("--meta_lr", type=float, default=2e-4)

    # 内环
    parser.add_argument("--inner_mode", type=str, default="anil", choices=["anil", "full", "ridge"])
    parser.add_argument("--inner_steps", type=int, default=18)
    parser.add_argument("--inner_lr", type=float, default=3e-3)
    parser.add_argument("--ridge_alpha", type=float, default=1.0)

    # 支持 / 查询划分（聚焦小样本）
    parser.add_argument("--support_fracs", type=str, default="0.1,0.3,0.5")
    parser.add_argument("--support_mode", type=str, default="uniform",
                        choices=["uniform", "prefix", "hybrid"])
    parser.add_argument("--query_frac", type=float, default=0.2)
    parser.add_argument("--soh_lo", type=float, default=0.5)
    parser.add_argument("--soh_hi", type=float, default=1.05)

    # 预训练与窗口裁剪
    parser.add_argument("--pretrain_epochs", type=int, default=12)
    parser.add_argument("--pretrain_lr", type=float, default=1e-3)
    parser.add_argument("--pretrain_batch", type=int, default=192)
    parser.add_argument("--max_task_windows", type=int, default=4096)
    parser.add_argument("--max_support_windows", type=int, default=512)
    parser.add_argument("--max_query_windows", type=int, default=2048)
    parser.add_argument("--max_pretrain_windows", type=int, default=4096)
    parser.add_argument(
        "--cache_windows",
        action="store_true",
        default=False,
        help="与完整版脚本兼容的占位标志，无实际作用",
    )

    # 物理项关闭
    parser.add_argument("--lambda_phy", type=float, default=0.0)
    parser.add_argument("--phy_warmup", action="store_true", default=False)
    parser.add_argument("--phy_fd", action="store_true", default=True)

    # 日志
    parser.add_argument("--log_every", type=int, default=5)
    parser.add_argument("--log_query_breakdown", action="store_true", default=False)

    # 快速模式开关
    parser.add_argument("--fast_mode", action="store_true", default=True,
                        help="开启快速模式（默认开启）")
    parser.add_argument("--no_fast_mode", dest="fast_mode", action="store_false",
                        help="关闭快速模式，使用完整版训练规模")

    return parser


def summarise_new_results(results_path: str, prev_rows: int) -> None:
    if not os.path.exists(results_path):
        print("[INFO] 未找到结果文件，跳过平均误差统计。")
        return

    try:
        df = pd.read_csv(results_path)
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] 读取结果文件失败：{exc}")
        return

    if prev_rows > 0:
        df = df.iloc[prev_rows:]

    if df.empty:
        print("[INFO] 本次运行未生成新的结果记录。")
        return

    summaries: Dict[str, Dict[str, float]] = {}
    for model, subset in df.groupby(df["model"].str.upper()):
        if subset.empty:
            continue
        summaries[model] = {
            "mae": float(subset["mae"].mean()),
            "rmse": float(subset["rmse"].mean()),
            "mape": float(subset["mape"].mean()),
        }

    if not summaries:
        print("[INFO] 新结果中没有有效的模型记录。")
        return

    print("\n[SUMMARY] Fast Reptile 平均误差 (新增记录)")
    for model in sorted(summaries.keys()):
        stats = summaries[model]
        print(f"   {model}: MAE={stats['mae']:.4f} | RMSE={stats['rmse']:.4f} | MAPE={stats['mape']:.2f}%")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    args.models = "TRANSFORMER,LSTM,TCN"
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
        except Exception:  # noqa: BLE001
            prev_rows = 0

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

    summarise_new_results(results_path, prev_rows)


if __name__ == "__main__":
    main()
