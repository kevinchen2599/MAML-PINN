# ============================================
# lobo_reptile_nometa_baseline.py
# LOBO + 监督微调对比（无元学习）
# 模型：Transformer / LSTM / TCN
# 支持集占比：0.1 / 0.2 / 0.3（突出小样本场景）
# ============================================

import os, argparse, copy, json, random, math
from typing import List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from torch.amp import autocast, GradScaler
from torch.nn.utils import weight_norm

# ========== 全局加速 ==========
torch.set_float32_matmul_precision("medium")
torch.backends.cudnn.benchmark = True


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("当前脚本要求可用的 CUDA 设备，请在 GPU 环境下运行。")
    torch.cuda.set_device(0)


# ========== 工具函数 ==========
def set_seed(s: int = 42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path

def list_csvs(root: str) -> List[str]:
    if not (isinstance(root, str) and os.path.isdir(root)):
        return []
    return sorted(
        [os.path.join(root, f) for f in os.listdir(root) if f.lower().endswith(".csv")]
    )

def resolve_amp_dtype(preferred: str) -> torch.dtype:
    preferred = (preferred or "").lower()
    if preferred not in {"fp16", "bf16"}:
        preferred = "bf16"
    if not torch.cuda.is_available():
        return torch.float32
    if preferred == "bf16":
        checker = getattr(torch.cuda, "is_bf16_supported", lambda: False)
        if checker():
            return torch.bfloat16
        print("[WARN] 当前 GPU 不支持 bfloat16，自动回退到 float16 AMP。")
    return torch.float16

def json_safe(obj):
    if isinstance(obj, (torch.dtype, np.dtype)):
        return str(obj)
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def make_grad_scaler(amp_enabled: bool, amp_dtype: torch.dtype) -> GradScaler:
    use_scaler = amp_enabled and amp_dtype == torch.float16
    return GradScaler(enabled=use_scaler)

def optimizer_step(loss: torch.Tensor, opt: torch.optim.Optimizer,
                   scaler: GradScaler, amp_enabled: bool, amp_dtype: torch.dtype,
                   params: List[torch.Tensor]) -> None:
    if not torch.isfinite(loss).all():
        print("[WARN] Loss 非有限值，跳过该批次更新。")
        if scaler.is_enabled():
            scaler.update()
        return
    if scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()


def maybe_downsample(X: np.ndarray, y: np.ndarray, limit: int) -> Tuple[np.ndarray, np.ndarray]:
    if limit is None or limit <= 0 or len(X) <= limit:
        return X.copy(), y.copy()
    idx = np.random.choice(len(X), size=min(limit, len(X)), replace=False)
    idx.sort()
    return X[idx].copy(), y[idx].copy()


# ========== 数据集 ==========
class BatterySeqDataset(Dataset):
    """每个 CSV 视为 1 个任务/电池；构造长度为 T 的滑动序列。"""

    def __init__(self, files: List[str], seq_len=8, scaler: StandardScaler | None = None,
                 soh_clip=(0.5, 1.05), min_len=None, feature_clip: float | None = None):
        self.files = files
        self.T = int(seq_len)
        self.scaler = scaler or StandardScaler()
        self.soh_clip = soh_clip
        self.min_len = max(self.T, min_len or self.T)
        self.feature_clip = feature_clip
        self.X, self.y, self.cols = self._load()

    def _try_capacity_col(self, df: pd.DataFrame) -> str | None:
        cand = ["capacity","Cap","cap","Q","q","Capacity","capacity(Ah)","Q_dis","Qd","QD"]
        for c in cand:
            if c in df.columns:
                return c
        return None

    def _load_one(self, f: str):
        try:
            df = pd.read_csv(f)
        except Exception as e:
            print(f"[WARN] read fail {f}: {e}")
            return None
        df = df.replace([np.inf, -np.inf], np.nan).dropna(how="any")
        cap_col = self._try_capacity_col(df)
        if cap_col is None:
            return None
        df = df[df[cap_col] > 0].copy()
        if len(df) < self.T:
            return None

        cap0 = float(df[cap_col].iloc[0])
        if cap0 <= 0:
            return None
        df["soh"] = df[cap_col] / max(cap0, 1e-6)
        lo, hi = self.soh_clip
        df = df[(df["soh"] >= lo) & (df["soh"] <= hi)].copy()
        if len(df) < self.T:
            return None

        df = df.reset_index(drop=True)
        df["cycle_idx"] = np.arange(len(df), dtype=np.float32)
        if len(df) > 1:
            df["cycle_idx"] = df["cycle_idx"] / float(len(df) - 1)
        else:
            df["cycle_idx"] = 0.0

        drop = {cap_col, "soh", "cycle"}
        feat = [c for c in df.columns if c not in drop]
        feat = [c for c in feat if c != "cycle_idx"] + ["cycle_idx"]

        if len(df) < self.min_len:
            return None
        df = df.reindex(columns=list(set(df.columns) | set(feat))).ffill().bfill()

        arr = df[feat].to_numpy(np.float32)
        yy = df["soh"].to_numpy(np.float32)

        Xs, ys = [], []
        for i in range(len(arr) - self.T + 1):
            Xs.append(arr[i:i+self.T])
            ys.append(yy[i+self.T-1])
        X = np.asarray(Xs, dtype=np.float32)
        y = np.asarray(ys, dtype=np.float32).reshape(-1, 1)
        return X, y, feat

    def _load(self):
        X_all, y_all, feats = [], [], None
        bad = 0
        for f in self.files:
            out = self._load_one(f)
            if out is None:
                bad += 1
                if bad <= 10:
                    print(f"[WARN] skip invalid csv: {os.path.basename(f)}")
                continue
            X, y, feat = out
            if feats is None:
                feats = feat
            X_all.append(X)
            y_all.append(y)
        if not X_all:
            raise ValueError("No valid sequences loaded.")
        X = np.concatenate(X_all, axis=0)
        y = np.concatenate(y_all, axis=0)

        if X.shape[-1] > 1:
            other = X[:, :, :-1].reshape(-1, X.shape[-1]-1)
            if not hasattr(self.scaler, "mean_"):
                other = self.scaler.fit_transform(other)
            else:
                other = self.scaler.transform(other)
            other = other.reshape(X.shape[0], X.shape[1], -1)
            X = np.concatenate([other, X[:, :, -1:]], axis=-1)

        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        if self.feature_clip is not None and self.feature_clip > 0:
            np.clip(X, -float(self.feature_clip), float(self.feature_clip), out=X)

        return X.astype(np.float32), y.astype(np.float32), feats or []

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.X[idx]), torch.from_numpy(self.y[idx])


# ========== 支持/查询划分 ==========
def split_support_query(X: np.ndarray, y: np.ndarray,
                        support_frac: float,
                        mode: str = "uniform",
                        query_frac: float = 0.2,
                        max_support: int = 0,
                        max_query: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(y)
    if n <= 1:
        xs, ys = maybe_downsample(X, y, max_support)
        xq, yq = maybe_downsample(X[:0], y[:0], max_query)
        return xs, ys, xq, yq

    qn = max(int(round(query_frac * n)), 1)
    q_idx = np.linspace(0, n-1, qn, dtype=int)
    mask = np.ones(n, dtype=bool)
    mask[q_idx] = False
    rem_idx = np.arange(n)[mask]

    k = max(int(round(support_frac * max(len(rem_idx), 1))), 1)
    if mode == "prefix":
        support_idx = rem_idx[:k]
    elif mode == "uniform":
        if len(rem_idx) == 0:
            support_idx = np.array([], dtype=int)
        else:
            pos = np.linspace(0, len(rem_idx)-1, k, dtype=int)
            support_idx = rem_idx[pos]
    elif mode == "hybrid":
        k1 = max(1, int(0.8 * k))
        k2 = k - k1
        pre = rem_idx[:min(k1, len(rem_idx))]
        if len(rem_idx) == 0:
            glob = np.array([], dtype=int)
        else:
            pos = np.linspace(0, len(rem_idx)-1, max(k2, 1), dtype=int)
            glob = rem_idx[pos]
        support_idx = np.unique(np.concatenate([pre, glob]))[:k]
    else:
        raise ValueError(f"Unknown support_mode={mode}")

    mask2 = np.ones(n, dtype=bool)
    mask2[support_idx] = False
    query_idx = np.arange(n)[mask2]
    query_idx = np.unique(np.concatenate([q_idx, query_idx]))

    xs = X[support_idx]
    ys = y[support_idx]
    xq = X[query_idx]
    yq = y[query_idx]

    xs, ys = maybe_downsample(xs, ys, max_support)
    xq, yq = maybe_downsample(xq, yq, max_query)
    return xs, ys, xq, yq


class TensorDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y
    def __len__(self) -> int:
        return len(self.y)
    def __getitem__(self, idx: int):
        return torch.from_numpy(self.X[idx]).float(), torch.from_numpy(self.y[idx]).float()


# ========== 模型 ==========
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        if x.size(1) > self.pe.size(1):
            raise ValueError(f"序列长度 {x.size(1)} 超过 PositionalEncoding 最大长度 {self.pe.size(1)}")
        return x + self.pe[:, :x.size(1), :]


class RangeHead(nn.Module):
    def __init__(self, in_ch, lo=0.5, hi=1.05):
        super().__init__()
        self.fc = nn.Linear(in_ch, 1)
        self.lo = float(lo)
        self.hi = float(hi)
    def forward(self, h):
        return torch.sigmoid(self.fc(h)) * (self.hi - self.lo) + self.lo


class TransformerReg(nn.Module):
    def __init__(self, step_feat, d_model=128, nhead=4, num_layers=3,
                 dim_feedforward=256, drop=0.1, lo=0.5, hi=1.05):
        super().__init__()
        self.input_proj = nn.Linear(step_feat, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=drop,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pos = PositionalEncoding(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(drop)
        self.head = RangeHead(d_model, lo, hi)

    def forward_features(self, x):
        h = self.input_proj(x)
        h = self.pos(h)
        h = self.encoder(h)
        h = self.norm(h[:, -1, :])
        return self.drop(h)

    def forward(self, x):
        return self.head(self.forward_features(x))


class LSTMReg(nn.Module):
    def __init__(self, step_feat, h=128, L=2, drop=0.1, lo=0.5, hi=1.05):
        super().__init__()
        self.rnn = nn.LSTM(step_feat, h, num_layers=L, batch_first=True, dropout=(drop if L > 1 else 0.0))
        self.proj = nn.Linear(h, h)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(h)
        self.drop = nn.Dropout(drop)
        self.head = RangeHead(h, lo, hi)

    def forward_features(self, x):
        out, _ = self.rnn(x)
        h = out[:, -1, :]
        h = self.proj(h)
        h = self.act(h)
        h = self.norm(h)
        return self.drop(h)

    def forward(self, x):
        return self.head(self.forward_features(x))


class TCNBlock(nn.Module):
    def __init__(self, cin, cout, d=1, drop=0.1):
        super().__init__()
        pad = (3 - 1) * d
        self.conv1 = weight_norm(nn.Conv1d(cin, cout, 3, dilation=d, padding=pad))
        self.bn1 = nn.GroupNorm(num_groups=min(4, cout), num_channels=cout)
        self.conv2 = weight_norm(nn.Conv1d(cout, cout, 3, dilation=d, padding=pad))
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
    def __init__(self, step_feat, ch=64, levels=3, drop=0.1, lo=0.5, hi=1.05):
        super().__init__()
        layers = []
        cin = step_feat
        for i in range(levels):
            layers.append(TCNBlock(cin, ch, d=2 ** i, drop=drop))
            cin = ch
        self.tcn = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.norm = nn.LayerNorm(ch)
        self.drop = nn.Dropout(drop)
        self.head = RangeHead(ch, lo, hi)

    def forward_features(self, x):
        x = x.transpose(1, 2)
        y = self.tcn(x)
        y = self.pool(y).squeeze(-1)
        y = self.norm(y)
        return self.drop(y)

    def forward(self, x):
        return self.head(self.forward_features(x))


def build_transformer(step_feat, args):
    return TransformerReg(
        step_feat,
        d_model=args.transformer_d_model,
        nhead=args.transformer_nhead,
        num_layers=args.transformer_layers,
        dim_feedforward=args.transformer_ffn_dim,
        drop=args.dropout,
        lo=args.soh_lo,
        hi=args.soh_hi,
    )

def build_lstm(step_feat, args):
    return LSTMReg(
        step_feat,
        h=args.rnn_hidden,
        L=args.rnn_layers,
        drop=args.dropout,
        lo=args.soh_lo,
        hi=args.soh_hi,
    )

def build_tcn(step_feat, args):
    return TCNReg(
        step_feat,
        ch=args.tcn_channels,
        levels=args.tcn_levels,
        drop=args.dropout,
        lo=args.soh_lo,
        hi=args.soh_hi,
    )

MODEL_BUILDERS = {
    "TRANSFORMER": build_transformer,
    "LSTM": build_lstm,
    "TCN": build_tcn,
}


# ========== 损失与指标 ==========
def get_loss(use_huber: bool, delta: float):
    return nn.HuberLoss(delta=delta) if use_huber else nn.MSELoss()

def eval_metrics(y: np.ndarray, p: np.ndarray) -> Tuple[float, float, float]:
    y = y.flatten()
    p = p.flatten()
    mae = float(np.mean(np.abs(p - y)))
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    mape = float(np.mean(np.abs((p - y) / (y + 1e-6)) * 100))
    return mae, rmse, mape


def encoder_forward(model: nn.Module, x: torch.Tensor):
    if hasattr(model, "forward_features"):
        return model.forward_features(x)
    raise ValueError("当前模型不支持 encoder_forward 调用")


def inner_ridge_predict(model: nn.Module, Xt: np.ndarray, Xs: np.ndarray, ys: np.ndarray,
                        device: torch.device) -> np.ndarray:
    with torch.no_grad():
        hs = encoder_forward(model, torch.from_numpy(Xs).to(device).float())
        hq = encoder_forward(model, torch.from_numpy(Xt).to(device).float())
    hs = hs.detach().cpu().numpy()
    hq = hq.detach().cpu().numpy()
    y = ys.reshape(-1, 1).astype(np.float32)

    lam = getattr(model, "ridge_alpha", 1.0)
    hm = hs.mean(axis=0, keepdims=True)
    ym = y.mean(axis=0, keepdims=True)
    hs_c = hs - hm
    y_c = y - ym
    I = np.eye(hs_c.shape[1], dtype=np.float32)
    w = np.linalg.solve(hs_c.T @ hs_c + lam * I, hs_c.T @ y_c)
    b = ym - hm @ w
    pq = (hq - hm) @ w + b
    return pq.astype(np.float32)


def select_trainable_params(model: nn.Module, mode: str) -> List[torch.nn.Parameter]:
    mode = mode.lower()
    if mode == "anil":
        for name, p in model.named_parameters():
            if "head" in name:
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)
        return list(model.head.parameters())
    elif mode == "full":
        for p in model.parameters():
            p.requires_grad_(True)
        return [p for p in model.parameters() if p.requires_grad]
    else:
        raise ValueError("inner_mode must be anil or full when使用梯度更新")


def finetune_and_eval(args, model: nn.Module, model_name: str,
                      X: np.ndarray, y: np.ndarray, support_frac: float,
                      device: torch.device) -> Tuple[float, float, float]:
    xs, ys, xq, yq = split_support_query(
        X,
        y,
        support_frac=support_frac,
        mode=args.support_mode,
        query_frac=args.query_frac,
        max_support=args.max_support_windows,
        max_query=args.max_query_windows,
    )
    if len(xs) < 1 or len(xq) < 1:
        return float("nan"), float("nan"), float("nan")

    if args.inner_mode == "ridge":
        pq = inner_ridge_predict(model, xq, xs, ys, device)
        return eval_metrics(yq, pq)

    params = select_trainable_params(model, args.inner_mode)
    if not params:
        return float("nan"), float("nan"), float("nan")

    opt = torch.optim.AdamW(params, lr=args.inner_lr, weight_decay=1e-4)
    amp_enabled = args.amp_enabled and args.amp_torch_dtype != torch.float32
    scaler = make_grad_scaler(amp_enabled, args.amp_torch_dtype)
    crit = get_loss(args.use_huber, args.huber_delta)

    train_ds = TensorDataset(xs, ys)
    loader = DataLoader(
        train_ds,
        batch_size=min(args.batch_size, len(train_ds)),
        shuffle=True,
        drop_last=False,
        num_workers=0,
        pin_memory=True,
    )

    model.train()
    for _ in range(args.inner_steps):
        for xb, yb in loader:
            xb = xb.to(device).float()
            yb = yb.to(device).float()
            opt.zero_grad(set_to_none=True)
            with autocast(device_type="cuda", dtype=args.amp_torch_dtype, enabled=amp_enabled):
                pred = model(xb)
                loss = crit(pred, yb)
            optimizer_step(loss, opt, scaler, amp_enabled, args.amp_torch_dtype, params)

    model.eval()
    xb = torch.from_numpy(xq).to(device).float()
    with torch.no_grad(), autocast(device_type="cuda", dtype=args.amp_torch_dtype, enabled=amp_enabled):
        pred = model(xb)
    if pred.dtype != torch.float32:
        pred = pred.to(torch.float32)
    pq = pred.detach().cpu().numpy().flatten()
    yq = yq.flatten()
    return eval_metrics(yq, pq)


# ========== 预训练 ==========
def pretrain_encoder(args, model: nn.Module, train_pool: List[Tuple[np.ndarray, np.ndarray]],
                     device: torch.device, model_name: str) -> None:
    if args.pretrain_epochs <= 0 or not train_pool:
        return
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.pretrain_lr, weight_decay=1e-4)
    amp_enabled = args.amp_enabled and args.amp_torch_dtype != torch.float32
    scaler = make_grad_scaler(amp_enabled, args.amp_torch_dtype)

    cap = getattr(args, "max_pretrain_windows", 0)
    sampled = []
    for X, y in train_pool:
        Xc, yc = maybe_downsample(X, y, cap)
        if len(Xc) > 0:
            sampled.append((Xc, yc))
    if not sampled:
        return

    Xs = np.concatenate([X for (X, _) in sampled], axis=0)
    ys = np.concatenate([y for (_, y) in sampled], axis=0)
    ds = TensorDataset(Xs, ys)
    loader = DataLoader(
        ds,
        batch_size=args.pretrain_batch,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    crit = get_loss(args.use_huber, args.huber_delta)

    for ep in range(1, args.pretrain_epochs + 1):
        tot, n = 0.0, 0
        for xb, yb in loader:
            xb = xb.to(device).float()
            yb = yb.to(device).float()
            opt.zero_grad(set_to_none=True)
            with autocast(device_type="cuda", dtype=args.amp_torch_dtype, enabled=amp_enabled):
                pred = model(xb)
                loss = crit(pred, yb)
            optimizer_step(loss, opt, scaler, amp_enabled, args.amp_torch_dtype, params)
            if torch.isfinite(loss).all():
                tot += loss.item() * len(yb)
                n += len(yb)
        if ep % max(1, args.log_every) == 0:
            print(f"[Pretrain {model_name} E{ep:03d}] loss={tot/max(1,n):.6f}")


# ========== 构建任务池 ==========
def maybe_downsample_task(X: np.ndarray, y: np.ndarray, limit: int) -> Tuple[np.ndarray, np.ndarray]:
    return maybe_downsample(X, y, limit)

def build_task_pool(root: str, seq_len=8, soh_lo=0.5, soh_hi=1.05,
                    feature_clip=None, max_task_windows: int = 0) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], StandardScaler, List[str]]:
    files = list_csvs(root)
    if not files:
        return [], None, []
    tasks, names = [], []
    shared_scaler = StandardScaler()

    X_list = []
    for f in files:
        try:
            ds_tmp = BatterySeqDataset(
                [f],
                seq_len=seq_len,
                scaler=shared_scaler,
                soh_clip=(soh_lo, soh_hi),
                feature_clip=feature_clip,
            )
            X_list.append(ds_tmp.X.reshape(-1, ds_tmp.X.shape[-1]))
        except Exception:
            continue
    if X_list:
        mat = np.concatenate(X_list, axis=0)
        if mat.shape[1] >= 2:
            shared_scaler.fit(mat[:, :-1])

    for f in files:
        try:
            ds = BatterySeqDataset(
                [f],
                seq_len=seq_len,
                scaler=shared_scaler,
                soh_clip=(soh_lo, soh_hi),
                feature_clip=feature_clip,
            )
            Xc, yc = maybe_downsample_task(ds.X, ds.y, max_task_windows)
            if len(Xc) == 0:
                continue
            if not np.all(np.isfinite(Xc)) or not np.all(np.isfinite(yc)):
                print(f"[WARN] skip {os.path.basename(f)}: 非有限值")
                continue
            tasks.append((Xc, yc))
            names.append(os.path.splitext(os.path.basename(f))[0])
        except Exception as e:
            print(f"[WARN] skip {os.path.basename(f)}: {e}")
            continue
    return tasks, shared_scaler, names


# ========== 主流程 ==========
def run(args):
    require_cuda()
    resolved_dtype = resolve_amp_dtype(args.amp_dtype)
    amp_enabled = args.amp and torch.cuda.is_available() and resolved_dtype != torch.float32
    args.amp_enabled = amp_enabled
    args.amp_torch_dtype = resolved_dtype
    if amp_enabled:
        if resolved_dtype == torch.bfloat16:
            print("[INFO] AMP 启用，dtype=bf16")
        else:
            print("[INFO] AMP 启用，dtype=fp16")
    else:
        print("[INFO] AMP 已关闭，将使用 FP32 训练。")

    ensure_dir(args.save_folder)
    dump_args = json_safe(vars(args).copy())
    dump_args.pop("amp_enabled", None)
    dump_args["amp_dtype_resolved"] = "bf16" if resolved_dtype == torch.bfloat16 else ("fp16" if resolved_dtype == torch.float16 else "fp32")
    with open(os.path.join(args.save_folder, "run_args_nometa.json"), "w", encoding="utf-8") as f:
        json.dump(dump_args, f, ensure_ascii=False, indent=2)

    datasets = {"XJTU": args.xjtu_data, "TJU": args.tju_data, "MIT": args.mit_data}
    out_csv = os.path.join(args.save_folder, "lobo_reptile_nometa_results.csv")
    fields = ["dataset", "heldout_battery", "model", "support_frac", "support_mode", "mae", "rmse", "mape"]
    if not os.path.exists(out_csv):
        pd.DataFrame(columns=fields).to_csv(out_csv, index=False, encoding="utf-8-sig")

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
        if value > 0.3:
            print(
                f"[WARN] support_frac={value} > 0.3，nometa 对比默认聚焦 0.1/0.2/0.3 的小样本场景，已跳过。"
            )
            continue
        parsed_fracs.append(value)

    support_fracs = sorted(set(parsed_fracs))
    if not support_fracs:
        raise ValueError("--support_fracs 至少需要一个有效的小数比例")

    models = [m.strip().upper() for m in getattr(args, "models", "").split(",") if m.strip()]
    if not models:
        models = list(MODEL_BUILDERS.keys())
    keep_models = [m for m in models if m in MODEL_BUILDERS]
    if not keep_models:
        raise ValueError("--models 必须包含 Transformer, LSTM, TCN 中的至少一个")

    device = torch.device("cuda")

    for ds_name, root in datasets.items():
        if not (isinstance(root, str) and os.path.isdir(root)):
            continue
        print(f"\n=== LOBO 对比（无元学习）@ {ds_name} (T={args.seq_len}) ===")
        tasks, _, names = build_task_pool(
            root,
            seq_len=args.seq_len,
            soh_lo=args.soh_lo,
            soh_hi=args.soh_hi,
            feature_clip=args.feature_clip,
            max_task_windows=args.max_task_windows,
        )
        if len(tasks) < 2:
            print(f"[WARN] {ds_name} has <2 batteries, skip.")
            continue
        print(f"[INFO] {ds_name} detected {len(tasks)} batteries: {names[:6]}...")

        for held_idx, held_name in enumerate(names):
            print(f"\n[Held-out] {held_name}")
            train_pool = [(X, y) for i, (X, y) in enumerate(tasks) if i != held_idx]
            X_held, y_held = tasks[held_idx]
            step_feat = tasks[0][0].shape[-1]

            for model_name in keep_models:
                print(f"--> 模型: {model_name}")
                builder = MODEL_BUILDERS[model_name]
                base_model = builder(step_feat, args).to(device)
                pretrain_encoder(args, base_model, train_pool, device, model_name)
                base_state = copy.deepcopy(base_model.state_dict())

                for sf in support_fracs:
                    model = builder(step_feat, args).to(device)
                    model.load_state_dict(base_state, strict=True)
                    if args.inner_mode == "ridge":
                        model.ridge_alpha = args.ridge_alpha
                    mae, rmse, mape = finetune_and_eval(args, model, model_name, X_held, y_held, sf, device)

                    row = {
                        "dataset": ds_name,
                        "heldout_battery": held_name,
                        "model": model_name,
                        "support_frac": sf,
                        "support_mode": args.support_mode,
                        "mae": mae,
                        "rmse": rmse,
                        "mape": mape,
                    }
                    pd.DataFrame([row]).to_csv(
                        out_csv,
                        mode="a",
                        header=False,
                        index=False,
                        encoding="utf-8-sig",
                    )
                    print(
                        f"   sf={sf:.2f} | MAE={mae:.4f} RMSE={rmse:.4f} MAPE={mape:.2f}%"
                    )

    print(f"\nAll done -> {out_csv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xjtu_data", type=str, default=r"C:\\Users\\陈星宇\\Desktop\\project\\测试数据集\\XJTU data")
    ap.add_argument("--tju_data", type=str, default=r"C:\\Users\\陈星宇\\Desktop\\project\\测试数据集\\TJU data")
    ap.add_argument("--mit_data", type=str, default=r"C:\\Users\\陈星宇\\Desktop\\project\\测试数据集\\MIT data\\2018-04-12")
    ap.add_argument("--save_folder", type=str, default=r"C:\\Users\\陈星宇\\Desktop\\project\\results\\exp3_lobo_reptile_nometa")

    ap.add_argument("--models", type=str, default="Transformer,LSTM,TCN")
    ap.add_argument("--seq_len", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--transformer_d_model", type=int, default=128)
    ap.add_argument("--transformer_nhead", type=int, default=4)
    ap.add_argument("--transformer_layers", type=int, default=3)
    ap.add_argument("--transformer_ffn_dim", type=int, default=256)
    ap.add_argument("--rnn_hidden", type=int, default=128)
    ap.add_argument("--rnn_layers", type=int, default=2)
    ap.add_argument("--tcn_channels", type=int, default=64)
    ap.add_argument("--tcn_levels", type=int, default=3)

    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--use_huber", action="store_true", default=True)
    ap.add_argument("--huber_delta", type=float, default=0.1)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--amp_dtype", type=str, default="bf16", choices=["fp16", "bf16"], help="AMP 精度类型")
    ap.add_argument("--feature_clip", type=float, default=6.0, help="标准化后特征绝对值裁剪阈值，0 表示不裁剪")

    ap.add_argument("--inner_mode", type=str, default="full", choices=["anil", "full", "ridge"])
    ap.add_argument("--inner_steps", type=int, default=50)
    ap.add_argument("--inner_lr", type=float, default=3e-3)
    ap.add_argument("--ridge_alpha", type=float, default=1.0)

    ap.add_argument(
        "--support_fracs",
        type=str,
        default="0.1,0.2,0.3",
        help="逗号分隔的支持集占比（限定≤0.3），默认聚焦于 0.1/0.2/0.3 等小样本场景",
    )
    ap.add_argument("--support_mode", type=str, default="uniform", choices=["uniform", "prefix", "hybrid"])
    ap.add_argument("--query_frac", type=float, default=0.2)
    ap.add_argument("--soh_lo", type=float, default=0.5)
    ap.add_argument("--soh_hi", type=float, default=1.05)

    ap.add_argument("--pretrain_epochs", type=int, default=30)
    ap.add_argument("--pretrain_lr", type=float, default=1e-3)
    ap.add_argument("--pretrain_batch", type=int, default=256)
    ap.add_argument("--max_task_windows", type=int, default=0)
    ap.add_argument("--max_support_windows", type=int, default=0)
    ap.add_argument("--max_query_windows", type=int, default=0)
    ap.add_argument("--max_pretrain_windows", type=int, default=0)
    ap.add_argument("--fast_mode", action="store_true", default=False)

    ap.add_argument("--log_every", type=int, default=5)

    args = ap.parse_args()
    args.inner_mode = args.inner_mode.lower()
    args.amp_dtype = args.amp_dtype.lower()
    if args.feature_clip < 0:
        args.feature_clip = 0.0

    if args.fast_mode:
        args.pretrain_epochs = min(args.pretrain_epochs, 10)
        args.inner_steps = min(args.inner_steps, 20)
        args.batch_size = min(args.batch_size, 192)
        args.pretrain_batch = min(args.pretrain_batch, 192)
        if args.max_task_windows <= 0:
            args.max_task_windows = 4096
        if args.max_pretrain_windows <= 0:
            args.max_pretrain_windows = 4096
        if args.max_support_windows <= 0:
            args.max_support_windows = 512
        if args.max_query_windows <= 0:
            args.max_query_windows = 2048

    set_seed(42)
    if args.fast_mode and torch.cuda.is_available():
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    ensure_dir(args.save_folder)
    run(args)
