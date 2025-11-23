# ============================================
# lobo_baselines_v2.py
# LOBO：每个 CSV 即一只电池；递归搜集文件；适配 XJTU/TJU/MIT
# 模型：Transformer / LSTM / TCN
# 结果：lobo_results.csv
# ============================================

import os, csv, glob, random, argparse, math
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from torch.nn.utils import weight_norm

# ------------------ 实用函数 ------------------
def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def ensure_dir(p): os.makedirs(p, exist_ok=True); return p

def list_csvs_recursive(root):
    """递归搜集 root 下所有 .csv 文件"""
    files = sorted(set(
        glob.glob(os.path.join(root, "*.csv")) +
        glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)
    ))
    return files

def group_each_file_is_a_battery(root, min_len=1):
    """
    每个 CSV 视为一只电池。返回 dict: {battery_id: [file_path]}
    battery_id = 文件名（不含扩展名）
    """
    files = list_csvs_recursive(root)
    g = {}
    for f in files:
        bid = os.path.splitext(os.path.basename(f))[0]
        g.setdefault(bid, []).append(f)
    # 过滤至少 min_len 个文件（MIT 一般是 1）
    g = {k: v for k, v in g.items() if len(v) >= min_len}
    if not g:
        raise ValueError(f"[group] {root} 下未找到可用 CSV；请检查路径/权限。")
    return g

# ------------------ 数据集 ------------------

CAP_ALIASES = [
    "capacity","Capacity","Cap","cap","discharge_capacity","Discharge_Capacity",
    "Qd","QD","Q_dis","Q_discharge","DischargeCapacity"
]
SOH_ALIASES = ["soh","SOH","SoH","Soh"]

class BatterySeqDataset(Dataset):
    """
    稳健版：
      - 先从原始 df 计算 soh（优先用 capacity，没有再找现成 soh）
      - y = soh_np（独立于特征 reindex，不会被误删）
      - 特征：除 {capacity/soh/cycle} 外 + 'cycle_idx'，对除 'cycle_idx' 外的列做分位裁剪+标准化
      - 滑窗长度 T，目标为窗口末帧 soh
    """
    def __init__(self, file_list, seq_len=8, scaler=None,
                 soh_min=0.5, soh_max=1.02, clip_quantile=(0.001, 0.999),
                 feat_ref=None):
        assert seq_len >= 1
        self.files = list(file_list)
        self.T = int(seq_len)
        self.scaler = scaler or StandardScaler()
        self.clip_q = clip_quantile
        self.soh_min = float(soh_min)
        self.soh_max = float(soh_max)
        self.feat_ref = list(feat_ref) if feat_ref is not None else None
        self.X, self.y, self.cols = self._load()
        self.input_dim = self.X.shape[-1] if self.X.ndim == 3 else 0

    def _find_first_col(self, df, aliases):
        # 兼容大小写与首尾空格
        cols = list(df.columns)
        norm_map = {c.strip().lower(): c for c in cols}
        for alias in aliases:
            key = alias.strip().lower()
            if key in norm_map:
                return norm_map[key]
        return None

    def _load(self):
        feature_frames = []   # 只存特征列的 df（不含 capacity/soh）
        label_arrays   = []   # 对应的 soh numpy
        feat_ref       = list(self.feat_ref) if self.feat_ref is not None else None

        for f in self.files:
            try:
                raw = pd.read_csv(f)
            except Exception as e:
                print(f"[WARN] 读取失败，跳过 {f}: {e}")
                continue

            raw = raw.replace([np.inf, -np.inf], np.nan).dropna(how="any")
            if len(raw) < self.T:
                print(f"[WARN] {os.path.basename(f)} 行数<{self.T}，跳过")
                continue

            # 找 capacity 或 soh 列
            cap_col = self._find_first_col(raw, CAP_ALIASES)
            soh_col = self._find_first_col(raw, SOH_ALIASES)

            if cap_col is not None:
                cap0 = float(raw[cap_col].iloc[0])
                if cap0 <= 0:
                    print(f"[WARN] {os.path.basename(f)} {cap_col}[0]<=0，跳过")
                    continue
                soh_np = (raw[cap_col].astype(float).to_numpy() / max(cap0, 1e-6)).astype(np.float32)
            elif soh_col is not None:
                soh_np = raw[soh_col].astype(float).to_numpy(np.float32)
            else:
                print(f"[WARN] {os.path.basename(f)} 找不到 capacity/soh 列，跳过")
                continue

            # SOH 合理范围过滤
            keep = (soh_np >= self.soh_min) & (soh_np <= self.soh_max)
            if not np.any(keep):
                print(f"[WARN] {os.path.basename(f)} SOH 在[{self.soh_min},{self.soh_max}]内为空，跳过")
                continue
            raw = raw.loc[keep].copy()
            soh_np = soh_np[keep]

            if len(raw) < self.T:
                print(f"[WARN] {os.path.basename(f)} 过滤后长度 < T({self.T})，跳过")
                continue

            # cycle_idx
            raw["cycle_idx"] = np.arange(len(raw)) / max(len(raw) - 1, 1)

            # 特征列（不含 capacity/soh/cycle）
            drop = set(CAP_ALIASES) | set(SOH_ALIASES) | {"cycle"}
            # 统一到原表头大小写匹配
            drop_real = set()
            low2orig = {c.strip().lower(): c for c in raw.columns}
            for d in drop:
                if d.strip().lower() in low2orig:
                    drop_real.add(low2orig[d.strip().lower()])

            feat_cols = [c for c in raw.columns if c not in drop_real]
            feat_cols = [c for c in feat_cols if c != "cycle_idx"] + ["cycle_idx"]

            # 记下第一只电池的特征列作为“参考列顺序”，后续电池按它对齐
            if feat_ref is None:
                feat_ref = feat_cols
            else:
                # 对齐：先补齐缺失列，再按 feat_ref 顺序重排
                missing = [c for c in feat_ref if c not in raw.columns]
                for m in missing:
                    raw[m] = np.nan
                # 若当前多出来一些列，不参与训练（忽略）
                feat_cols = feat_ref

            df_feat = raw.reindex(columns=feat_cols).ffill().bfill()

            # 标准化：除最后一列 cycle_idx 外
            arr = df_feat.to_numpy(np.float32)  # [L, F]
            if arr.shape[1] > 1:
                other = arr[:, :-1]
                # 分位裁剪
                lo = np.nanquantile(other, self.clip_q[0], axis=0)
                hi = np.nanquantile(other, self.clip_q[1], axis=0)
                other = np.clip(other, lo, hi)
                # 共享 scaler
                if not hasattr(self.scaler, "mean_"):
                    other = self.scaler.fit_transform(other)
                else:
                    other = self.scaler.transform(other)
                arr = np.concatenate([other, arr[:, -1:]], axis=1)

            # 滑窗
            L = len(arr)
            for i in range(L - self.T + 1):
                feature_frames.append(arr[i:i+self.T])
                label_arrays.append(soh_np[i + self.T - 1])

        if len(feature_frames) == 0:
            raise ValueError("未成功加载任何样本：请检查列名/soh阈值/seq_len。")

        X = np.stack(feature_frames, axis=0).astype(np.float32)      # [N, T, F]
        y = np.array(label_arrays, dtype=np.float32).reshape(-1, 1)  # [N,1]
        self.feat_ref = feat_ref
        return X, y, feat_ref


    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return torch.from_numpy(self.X[i]), torch.from_numpy(self.y[i])

def make_loader(ds, batch_size, num_workers, shuffle, drop_last=False):
    bs = max(1, min(int(batch_size), len(ds)))
    return DataLoader(ds, batch_size=bs, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=True, drop_last=drop_last)

def maybe_downsample(X, y, limit):
    if limit is None or limit <= 0 or len(X) <= limit:
        return X.copy(), y.copy()
    idx = np.random.choice(len(X), size=min(limit, len(X)), replace=False)
    idx.sort()
    return X[idx].copy(), y[idx].copy()


def split_support_query(X, y, support_frac, query_frac=0.2, max_support=None, max_query=None):
    """仿照 Reptile 实验，从给定序列中拆分支持集与查询集。"""
    n = len(y)
    if n <= 1:
        xs, ys = maybe_downsample(X, y, max_support)
        xq, yq = maybe_downsample(X[:0], y[:0], max_query)
        return xs, ys, xq, yq

    qn = max(int(round(query_frac * n)), 1)
    q_idx = np.linspace(0, n - 1, qn, dtype=int)
    mask = np.ones(n, dtype=bool)
    mask[q_idx] = False
    rem_idx = np.arange(n)[mask]

    if len(rem_idx) == 0:
        support_idx = np.arange(n)
    else:
        k = max(int(round(support_frac * len(rem_idx))), 1)
        k = min(k, len(rem_idx))
        pos = np.linspace(0, len(rem_idx) - 1, k, dtype=int)
        support_idx = rem_idx[pos]

    mask2 = np.ones(n, dtype=bool)
    mask2[support_idx] = False
    query_idx = np.arange(n)[mask2]
    query_idx = np.unique(np.concatenate([q_idx, query_idx]))

    xs = X[support_idx].copy()
    ys = y[support_idx].copy()
    xq = X[query_idx].copy()
    yq = y[query_idx].copy()

    xs, ys = maybe_downsample(xs, ys, max_support)
    xq, yq = maybe_downsample(xq, yq, max_query)

    return xs, ys, xq, yq

def split_train_val(X, y, val_frac=0.2):
    n = len(X)
    if n <= 1:
        return X.copy(), y.copy(), X.copy(), y.copy()

    val_n = max(int(round(n * val_frac)), 1)
    idx = np.random.permutation(n)
    val_idx = idx[:val_n]
    train_idx = idx[val_n:]
    if len(train_idx) == 0:
        train_idx = idx[:-1]
        val_idx = idx[-1:]

    return X[train_idx].copy(), y[train_idx].copy(), X[val_idx].copy(), y[val_idx].copy()

def tensor_loader_from_arrays(X, y, batch_size, num_workers, shuffle):
    if len(X) == 0:
        return None
    ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float())
    return make_loader(ds, batch_size, num_workers, shuffle, drop_last=False)

# ------------------ 模型 ------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2048):
        super().__init__()
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        # x: [B, T, C]
        if x.size(1) > self.pe.size(1):
            raise ValueError(f"序列长度 {x.size(1)} 超过 PositionalEncoding 最大长度 {self.pe.size(1)}")
        return x + self.pe[:, :x.size(1), :]

class TransformerReg(nn.Module):
    def __init__(self, step_feat, d_model=128, nhead=4, num_layers=2, dim_feedforward=256, drop=0.1):
        super().__init__()
        self.input_proj = nn.Linear(step_feat, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                               dim_feedforward=dim_feedforward,
                                               dropout=drop, batch_first=True,
                                               activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.pos = PositionalEncoding(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d_model, 1))

    def forward(self, x):
        h = self.input_proj(x)
        h = self.pos(h)
        h = self.encoder(h)
        h = self.norm(h[:, -1, :])
        return self.head(h)

class LSTMReg(nn.Module):
    def __init__(self, step_feat, h=128, L=2, drop=0.1):
        super().__init__()
        self.rnn = nn.LSTM(step_feat, h, num_layers=L, batch_first=True, dropout=(drop if L > 1 else 0.0))
        self.head = nn.Linear(h, 1)
    def forward(self, x):
        out, _ = self.rnn(x); return self.head(out[:, -1, :])

class TCNBlock(nn.Module):
    def __init__(self, cin, cout, k=3, d=1, drop=0.1):
        super().__init__()
        pad = (k - 1) * d
        self.conv1 = weight_norm(nn.Conv1d(cin, cout, k, dilation=d, padding=pad))
        self.bn1 = nn.GroupNorm(num_groups=min(4, cout), num_channels=cout)
        self.conv2 = weight_norm(nn.Conv1d(cout, cout, k, dilation=d, padding=pad))
        self.bn2 = nn.GroupNorm(num_groups=min(4, cout), num_channels=cout)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)
        self.down = weight_norm(nn.Conv1d(cin, cout, 1)) if cin != cout else nn.Identity()

    def forward(self, x):
        y = self.conv1(x)
        y = self.bn1(y)
        y = self.act(y)
        y = self.drop(y)
        y = self.conv2(y)
        y = self.bn2(y)
        y = self.act(y)
        y = y[..., :x.size(-1)]

        res = self.down(x)
        if res.size(-1) != x.size(-1):
            res = res[..., :x.size(-1)]
        return y + res

class TCNReg(nn.Module):
    def __init__(self, step_feat, ch=64, levels=3, drop=0.1):
        super().__init__()
        layers = []; cin = step_feat
        for i in range(levels):
            layers.append(TCNBlock(cin, ch, k=3, d=2 ** i, drop=drop)); cin = ch
        self.tcn = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.norm = nn.LayerNorm(ch)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(ch, 1)

    def forward_features(self, x):
        x = x.transpose(1, 2)  # [B, F, T]
        y = self.tcn(x)
        y = self.pool(y).squeeze(-1)
        y = self.norm(y)
        return self.drop(y)

    def forward(self, x):
        h = self.forward_features(x)
        return self.head(h)

class TorchTrainer:
    def __init__(self, args, model, *, name=None, checkpoint_name=None):
        self.d = torch.device("cuda")
        self.args = args
        self.m = model.to(self.d)
        self.name = name or self.m.__class__.__name__
        self.opt = torch.optim.AdamW(self.m.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        self.crit = nn.HuberLoss(delta=args.huber_delta) if args.use_huber else nn.MSELoss()
        self.best = np.inf; self.bad = 0
        ckpt_basename = checkpoint_name or f"best_{self.name}.pt"
        self.ckpt = os.path.join(self.args.save_folder, ckpt_basename)

    def train(self, train_loader, val_loader):
        for ep in range(self.args.epochs):
            self.m.train(); tot = 0.0; n = 0
            for xb, yb in train_loader:
                xb = xb.to(self.d).float(); yb = yb.to(self.d).float()
                self.opt.zero_grad(set_to_none=True)
                pred = self.m(xb); L = self.crit(pred, yb)
                L.backward(); torch.nn.utils.clip_grad_norm_(self.m.parameters(), 1.0)
                self.opt.step()
                tot += L.item() * len(yb); n += len(yb)
            v = self.evaluate(val_loader)[0]
            if v < self.best - 1e-6:
                self.best = v; self.bad = 0
                ensure_dir(self.args.save_folder)
                torch.save(self.m.state_dict(), self.ckpt)
            else:
                self.bad += 1
                if self.bad >= self.args.patience:
                    print(f"[EarlyStop] {ep+1}"); break
            print(f"[{self.name} E{ep+1:03d}] train={tot/max(1,n):.6f} | val={v:.6f}")

        if os.path.exists(self.ckpt):
            self.m.load_state_dict(torch.load(self.ckpt, map_location=self.d), strict=False)

    @torch.no_grad()
    def evaluate(self, loader):
        self.m.eval(); ys, ps, tot = [], [], 0.0
        for xb, yb in loader:
            xb = xb.to(self.d).float(); yb = yb.to(self.d).float()
            pred = self.m(xb); L = self.crit(pred, yb)
            tot += L.item() * len(yb); ys.append(yb.cpu().numpy()); ps.append(pred.cpu().numpy())
        y = np.concatenate(ys, 0).flatten(); p = np.concatenate(ps, 0).flatten()
        mae = float(np.mean(np.abs(p - y)))
        rmse = float(np.sqrt(np.mean((p - y) ** 2)))
        r2 = 1 - float(np.sum((y - p) ** 2)) / (float(np.sum((y - np.mean(y)) ** 2)) + 1e-6)
        mape = float(np.mean(np.abs((p - y) / (y + 1e-6)) * 100))
        return tot / max(len(y), 1), mae, mape, rmse, r2

    def finetune(self, train_loader, val_loader=None, epochs=0):
        if train_loader is None or epochs <= 0:
            return
        opt = torch.optim.AdamW(self.m.parameters(), lr=self.args.finetune_lr,
                                weight_decay=self.args.weight_decay)
        crit = self.crit
        for ep in range(epochs):
            self.m.train(); tot = 0.0; n = 0
            for xb, yb in train_loader:
                xb = xb.to(self.d).float(); yb = yb.to(self.d).float()
                opt.zero_grad(set_to_none=True)
                pred = self.m(xb); L = crit(pred, yb)
                L.backward(); torch.nn.utils.clip_grad_norm_(self.m.parameters(), 1.0)
                opt.step()
                tot += L.item() * len(yb); n += len(yb)
            msg = f"[{self.name} FT{ep+1:03d}] train={tot/max(1,n):.6f}"
            if val_loader is not None:
                v = self.evaluate(val_loader)[0]
                msg += f" | val={v:.6f}"
            print(msg)

# ------------------ 主流程（LOBO） ------------------
def run(args):
    ensure_dir(args.save_folder)
    out_csv = os.path.join(args.save_folder, "lobo_results.csv")
    fields = ["dataset","heldout_battery","support_frac","model","mae","rmse","r2","mape"]
    if not os.path.exists(out_csv):
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    model_flags = set(args.models)

    # 三个数据集：均采用“一文件=一电池”
    datasets = {
        "XJTU": args.xjtu_data,
        "TJU":  args.tju_data,
        "MIT":  args.mit_data
    }

    for ds_name, root in datasets.items():
        if not (isinstance(root, str) and os.path.isdir(root)):
            continue

        print(f"\n=== LOBO @ {ds_name} (T={args.seq_len}) ===")
        groups = group_each_file_is_a_battery(root, min_len=1)
        bat_ids = sorted(groups.keys())

        for bid in bat_ids:
            test_files = groups[bid]
            train_groups = {k: v for k, v in groups.items() if k != bid}
            train_files = [f for files in train_groups.values() for f in files]

            scaler = None
            feat_ref = None
            if train_files:
                try:
                    base_ds = BatterySeqDataset(train_files, seq_len=args.seq_len)
                    scaler = base_ds.scaler
                    feat_ref = base_ds.cols
                except ValueError:
                    scaler = None
                    feat_ref = None

            try:
                ted = BatterySeqDataset(
                    test_files,
                    seq_len=args.seq_len,
                    scaler=scaler,
                    feat_ref=feat_ref,
                )
            except ValueError as e:
                print(f"[WARN] {ds_name}/{bid} 测试电池加载失败：{e}")
                continue

            if scaler is None:
                scaler = ted.scaler
            if feat_ref is None:
                feat_ref = ted.cols

            step_feat = ted.input_dim

            print(
                f"[{ds_name}] holdout={bid} | train_batteries={len(train_groups)} | test_files={len(test_files)}"
            )
            print(
                f"   training_files={len(train_files)} | target_sequences={len(ted)} | T={args.seq_len}"
            )

            support_fracs = [f for f in args.support_fracs if 0 < f <= 1]
            if not support_fracs:
                raise ValueError("support_fracs 至少包含一个位于 (0,1] 的数值")

            for support_frac in support_fracs:
                train_support_X, train_support_y = [], []
                used_batteries = 0
                for other_id, files in train_groups.items():
                    try:
                        ds_other = BatterySeqDataset(
                            files,
                            seq_len=args.seq_len,
                            scaler=scaler,
                            feat_ref=feat_ref,
                        )
                        if scaler is None:
                            scaler = ds_other.scaler
                        if feat_ref is None:
                            feat_ref = ds_other.cols
                    except ValueError as e:
                        print(f"   [WARN] 训练电池 {other_id} 加载失败：{e}")
                        continue
                    Xs, ys, _, _ = split_support_query(
                        ds_other.X,
                        ds_other.y,
                        support_frac,
                        args.query_frac,
                        max_support=args.max_source_support,
                        )
                    if len(Xs) == 0:
                        print(f"   [WARN] 训练电池 {other_id} support_frac={support_frac:.2f} 样本不足，跳过该电池")
                        continue
                    train_support_X.append(Xs)
                    train_support_y.append(ys)
                    used_batteries += 1

                if not train_support_X:
                    print(f"   [WARN] support_frac={support_frac:.2f} 训练电池均无可用支持集，跳过")
                    continue

                X_train_all = np.concatenate(train_support_X, axis=0)
                y_train_all = np.concatenate(train_support_y, axis=0)
                X_train_all, y_train_all = maybe_downsample(
                    X_train_all, y_train_all, args.max_total_train
                )
                Xtr, ytr, Xval, yval = split_train_val(X_train_all, y_train_all, args.val_frac)

                train_loader = tensor_loader_from_arrays(
                    Xtr, ytr, args.batch_size, args.num_workers, shuffle=True
                )
                val_loader = tensor_loader_from_arrays(
                    Xval, yval, args.batch_size, args.num_workers, shuffle=False
                )

                if train_loader is None:
                    print(f"   [WARN] support_frac={support_frac:.2f} 训练数据不足，跳过")
                    continue
                if val_loader is None:
                    val_loader = train_loader

                Xs_t, ys_t, Xq, yq = split_support_query(
                    ted.X,
                    ted.y,
                    support_frac,
                    args.query_frac,
                    max_support=args.max_target_support,
                    max_query=args.max_target_query,
                )
                if len(Xs_t) == 0 or len(Xq) == 0:
                    print(
                        f"   [WARN] support_frac={support_frac:.2f} 目标电池拆分失败 (support={len(Xs_t)}, query={len(Xq)})，跳过"
                    )
                    continue

                Xft, yft, Xft_val, yft_val = split_train_val(Xs_t, ys_t, args.val_frac)
                ft_loader = tensor_loader_from_arrays(
                    Xft, yft, args.batch_size, args.num_workers, shuffle=True
                )
                ft_val_loader = tensor_loader_from_arrays(
                    Xft_val, yft_val, args.batch_size, args.num_workers, shuffle=False
                )
                query_loader = tensor_loader_from_arrays(
                    Xq, yq, args.batch_size, args.num_workers, shuffle=False
                )

                if ft_loader is None or query_loader is None:
                    print(
                        f"   [WARN] support_frac={support_frac:.2f} 微调/评估数据不足 (ft={len(Xft)}, query={len(Xq)})，跳过"
                    )
                    continue
                if ft_val_loader is None:
                    ft_val_loader = ft_loader

                sup_train = len(Xtr)
                val_n = len(Xval)
                ft_n = len(Xft)
                ft_val_n = len(Xft_val)
                query_n = len(Xq)
                frac_tag = f"{support_frac:.2f}"
                print(
                    f"   --- Support {frac_tag} --- train_support={sup_train} (batteries={used_batteries}) "
                    f"| target_ft={ft_n} val={ft_val_n} | query={query_n}"
                )

                results = []
                models_to_run = []

                if "TRANSFORMER" in model_flags:
                    models_to_run.append(
                        (
                            "Transformer",
                            TransformerReg(
                                step_feat,
                                args.transformer_d_model,
                                args.transformer_nhead,
                                args.transformer_layers,
                                args.transformer_ffn_dim,
                                args.dropout,
                            ),
                        )
                    )

                if "LSTM" in model_flags:
                    models_to_run.append(
                        (
                            "LSTM",
                            LSTMReg(step_feat, args.rnn_hidden, args.rnn_layers, args.dropout),
                        )
                    )

                if "TCN" in model_flags:
                    models_to_run.append(
                        (
                            "TCN",
                            TCNReg(step_feat, args.tcn_channels, args.tcn_levels, args.dropout),
                        )
                    )

                if not models_to_run:
                    print("   [WARN] 未选择任何模型，跳过当前支持集设置")
                    continue

                for model_name, model in models_to_run:
                    ckpt = f"best_{model_name}_support{frac_tag.replace('.', 'p')}.pt"
                    trainer = TorchTrainer(
                        args,
                        model,
                        name=model_name,
                        checkpoint_name=ckpt,
                    )
                    trainer.train(train_loader, val_loader)
                    trainer.finetune(ft_loader, ft_val_loader, epochs=args.finetune_epochs)
                    _, mae, mape, rmse, r2 = trainer.evaluate(query_loader)
                    results.append((model_name, mae, rmse, r2, mape))

                for model_name, mae, rmse, r2, mape in results:
                    print(
                        f"      {model_name:12s} -> MAE={mae:.5f} | RMSE={rmse:.5f} | R2={r2:.4f} | MAPE={mape:.3f}%"
                    )
                    with open(out_csv, "a", newline="", encoding="utf-8") as f:
                        csv.DictWriter(f, fieldnames=fields).writerow({
                            "dataset": ds_name,
                            "heldout_battery": bid,
                            "support_frac": float(support_frac),
                            "model": model_name,
                            "mae": float(mae),
                            "rmse": float(rmse),
                            "r2": float(r2),
                            "mape": float(mape),
                        })

            print(f"[DONE] {ds_name}/{bid}")

    print(f"\n全部结果 -> {out_csv}\n提示：可用前面给你的可视化脚本（箱线图+热图等）直接画图。")

# ------------------ CLI ------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xjtu_data", type=str, default=r"C:\Users\陈星宇\Desktop\project\测试数据集\XJTU data")
    ap.add_argument("--tju_data",  type=str, default=r"C:\Users\陈星宇\Desktop\project\测试数据集\TJU data")
    ap.add_argument("--mit_data",  type=str, default=r"C:\Users\陈星宇\Desktop\project\测试数据集\MIT data\2018-04-12")
    ap.add_argument("--save_folder", type=str, default=r"C:\Users\陈星宇\Desktop\project\results\lobo_v2")

    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--use_huber", action="store_true", default=True)
    ap.add_argument("--huber_delta", type=float, default=0.02)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--num_workers", type=int, default=0)

    ap.add_argument("--transformer_d_model", type=int, default=128)
    ap.add_argument("--transformer_nhead", type=int, default=4)
    ap.add_argument("--transformer_layers", type=int, default=3)
    ap.add_argument("--transformer_ffn_dim", type=int, default=256)

    ap.add_argument("--seq_len", type=int, default=8)
    ap.add_argument("--rnn_hidden", type=int, default=128)
    ap.add_argument("--rnn_layers", type=int, default=2)
    ap.add_argument("--tcn_channels", type=int, default=64)
    ap.add_argument("--tcn_levels", type=int, default=3)
    ap.add_argument("--models", type=str, default="TCN")
    ap.add_argument(
        "--support_fracs",
        type=str,
        default="0.1,0.2,0.3",
        help="逗号分隔的支持集占比，默认仅覆盖 ≤0.3 的小样本比例",
    )
    ap.add_argument("--query_frac", type=float, default=0.2)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--finetune_epochs", type=int, default=30)
    ap.add_argument("--finetune_lr", type=float, default=2e-3)
    ap.add_argument("--max_source_support", type=int, default=0,
                    help="限制每个非目标电池采样的支持窗口数（0 表示不限制）")
    ap.add_argument("--max_total_train", type=int, default=0,
                    help="限制聚合后的非目标支持窗口总数（0 表示不限制）")
    ap.add_argument("--max_target_support", type=int, default=0,
                    help="限制目标电池用于微调的支持窗口数")
    ap.add_argument("--max_target_query", type=int, default=0,
                    help="限制目标电池用于评估的查询窗口数")
    ap.add_argument("--fast_mode", action="store_true", default=False,
                    help="启用快速模式，自动缩短训练轮次并限制窗口数量以加快运行速度")

    args = ap.parse_args()

    parsed_fracs = []
    for token in args.support_fracs.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            value = float(token)
        except ValueError:
            print(f"[WARN] 无法解析 support_frac='{token}'，已跳过。")
            continue
        if not (0.0 < value <= 1.0):
            print(f"[WARN] support_frac={value} 不在 (0,1] 范围内，已跳过。")
            continue
        if value > 0.5:
            print(f"[WARN] support_frac={value} > 0.5，如需凸显小样本优势建议改用 ≤0.5 的取值。")
        parsed_fracs.append(value)

    args.support_fracs = sorted(set(parsed_fracs))
    if not args.support_fracs:
        raise ValueError("--support_fracs 至少需要一个有效的小数比例")
    args.models = [m.strip().upper() for m in args.models.split(",") if m.strip()]
    allowed_models = {"TRANSFORMER", "LSTM", "TCN"}
    args.models = [m for m in args.models if m in allowed_models]
    if not args.models:
        raise ValueError("--models 至少需要包含 TRANSFORMER/LSTM/TCN 中的一个")
    if args.finetune_lr is None:
        args.finetune_lr = args.lr
    if args.fast_mode:
        args.epochs = min(args.epochs, 40)
        args.finetune_epochs = min(args.finetune_epochs, 12)
        args.patience = min(args.patience, 8)
        if args.max_source_support <= 0:
            args.max_source_support = 1024
        if args.max_total_train <= 0:
            args.max_total_train = 4096
        if args.max_target_support <= 0:
            args.max_target_support = 512
        if args.max_target_query <= 0:
            args.max_target_query = 2048
        args.batch_size = min(args.batch_size, 256)

    set_seed(42)
    if args.fast_mode and torch.cuda.is_available():
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    ensure_dir(args.save_folder)
    run(args)
