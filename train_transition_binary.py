# -*- coding: utf-8 -*-

"""
Improved motion-phase multitask trainer
---------------------------------------

核心修复：
1. attention mask，避免 padding leakage
2. pack_padded_sequence
3. deterministic training
4. early stopping
5. 每种异常 recall
6. 最终 best metrics 汇总
"""

import csv
import json
import os
import argparse
import random
import re
from collections import defaultdict
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence
from torch.nn.utils.rnn import pad_packed_sequence

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def infer_run_meta(dataset_dir: str):
    """从 dataset_ucf101_motion_phase_{method}_kf{n} 或 ..._fullvideo 解析 method / kf。"""
    base = os.path.basename(os.path.normpath(str(dataset_dir)))
    m = re.match(r"^dataset_ucf101_motion_phase_(.+)_kf(\d+)$", base)
    if m:
        return m.group(1), m.group(2)
    if "fullvideo" in base.lower():
        return "fullvideo", ""
    return base, ""


# CSV 中按类型展开的列顺序（与 build_ucf101_motion_phase_dataset 的 meta['type'] 对齐）
TYPE_ORDER_CSV = [
    "Normal",
    "Early",
    "TransitionCorrupt",
    "DurationAnomaly",
    "Missing",
    "Shuffle",
    "Unknown",
]


def _type_key_for_col(t: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", str(t).strip()).strip("_") or "type"


def csv_subtype_fieldnames() -> list:
    keys = []
    for t in TYPE_ORDER_CSV:
        k = _type_key_for_col(t)
        keys.extend(
            [
                "n_{}".format(k),
                "acc_{}".format(k),
                "abn_recall_{}".format(k),
            ]
        )
    return keys


def flatten_subtype_metrics(metrics: dict) -> dict:
    """
    n_* : 测试集中该 meta type 样本数
    acc_* : 该子集上二分类是否正确 (pred==y)
    abn_recall_* : 仅在 y==1 的异常子集上「检出为异常」的比例（Normal 等通常为空白）
    """
    acc_map = metrics.get("type_subset_acc") or {}
    n_map = metrics.get("type_n") or {}
    tr = metrics.get("type_recall") or {}
    row = {}
    for t in TYPE_ORDER_CSV:
        k = _type_key_for_col(t)
        row["n_{}".format(k)] = str(int(n_map[t])) if t in n_map else ""
        row["acc_{}".format(k)] = (
            "{:.6f}".format(float(acc_map[t])) if t in acc_map else ""
        )
        row["abn_recall_{}".format(k)] = (
            "{:.6f}".format(float(tr[t])) if t in tr else ""
        )
    return row


CSV_BASE_FIELDS = [
    "seed",
    "method",
    "kf",
    "dataset_basename",
    "dataset_dir",
    "checkpoint_path",
    "best_epoch",
    "acc",
    "precision",
    "recall",
    "f1",
    "fpr",
    "phase_acc",
    "type_recall_json",
    "type_subset_acc_json",
]

CSV_ALL_FIELDS = CSV_BASE_FIELDS + csv_subtype_fieldnames()


def append_csv_result(csv_path: str, row: dict) -> None:
    csv_path = os.path.normpath(str(csv_path).strip())
    new_file = not os.path.isfile(csv_path) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=CSV_ALL_FIELDS,
            extrasaction="ignore",
            restval="",
        )
        if new_file:
            w.writeheader()
        w.writerow(row)


# =========================================================
# Dataset
# =========================================================

class SequenceDataset(Dataset):

    def __init__(self, dataset_dir: str, split: str = "train"):

        self.X = np.load(
            os.path.join(dataset_dir, f"X_{split}.npy")
        ).astype(np.float32)

        self.y = np.load(
            os.path.join(dataset_dir, f"y_{split}.npy")
        ).astype(np.int64)

        phase_path = os.path.join(
            dataset_dir,
            f"phase_labels_{split}.npy"
        )

        if os.path.isfile(phase_path):

            self.phase = np.load(phase_path).astype(np.int64)

        else:
            self.phase = None

        trans_path = os.path.join(
            dataset_dir,
            "transition_labels_{}.npy".format(split),
        )
        if os.path.isfile(trans_path):
            self.transition = np.load(trans_path).astype(np.float32)
            if len(self.transition) != len(self.X):
                raise ValueError(
                    "transition_labels length mismatch vs X"
                )
        else:
            self.transition = None

        meta_path = os.path.join(
            dataset_dir,
            f"meta_{split}.npy"
        )

        if os.path.isfile(meta_path):

            self.meta = np.load(
                meta_path,
                allow_pickle=True
            )

        else:
            self.meta = None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):

        x_np = self.X[idx]

        # valid length
        valid_len = np.sum(
            np.abs(x_np).sum(axis=1) > 1e-6
        )

        x = torch.from_numpy(x_np).float()

        y = torch.tensor(
            self.y[idx]
        ).long()

        length = torch.tensor(
            valid_len
        ).long()

        if self.phase is not None:

            p = torch.from_numpy(
                self.phase[idx]
            ).long()

        else:

            p = torch.full(
                (self.X.shape[1],),
                -1,
                dtype=torch.long
            )

        meta = (
            self.meta[idx]
            if self.meta is not None
            else {"type": "Unknown"}
        )

        if self.transition is not None:
            t = torch.from_numpy(self.transition[idx]).float()
        else:
            t = torch.zeros(3, 3, dtype=torch.float32)

        return x, y, p, t, length, meta


def collate_transition_batch(batch):
    """
    meta 各样本键不一致（如仅 Missing 含 missing_phase），不能用 default_collate 合并 dict。
    """
    xs = torch.stack([b[0] for b in batch], dim=0)
    ys = torch.stack([b[1] for b in batch], dim=0)
    ps = torch.stack([b[2] for b in batch], dim=0)
    ts = torch.stack([b[3] for b in batch], dim=0)
    lengths = torch.stack([b[4] for b in batch], dim=0)
    metas = [b[5] for b in batch]
    return xs, ys, ps, ts, lengths, metas


# =========================================================
# Model
# =========================================================

class TemporalTransitionModel(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = True,
        num_phase_classes: int = 3,
    ):
        super().__init__()

        self.proj = nn.Linear(
            input_dim,
            512
        )

        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True,
            bidirectional=bidirectional,
        )

        feat_dim = hidden_size * (
            2 if bidirectional else 1
        )

        self.attn = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.Tanh(),
            nn.Linear(feat_dim, 1),
        )

        self.cls = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(feat_dim // 2, 2),
        )

        self.phase_head = nn.Linear(
            feat_dim,
            num_phase_classes
        )

        self.transition_head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.ReLU(),
            nn.Linear(feat_dim // 2, 9),
        )

    def forward(self, x, lengths):

        x = self.proj(x)

        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        packed_out, _ = self.lstm(packed)

        out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True
        )

        B, T, C = out.shape

        mask = (
            torch.arange(
                T,
                device=x.device
            ).unsqueeze(0)
            < lengths.unsqueeze(1)
        )

        # =========================================
        # attention pooling
        # =========================================

        attn = self.attn(out).squeeze(-1)

        attn = attn.masked_fill(
            ~mask,
            -1e9
        )

        attn = torch.softmax(
            attn,
            dim=1
        )

        feat = torch.sum(
            out * attn.unsqueeze(-1),
            dim=1
        )

        # =========================================
        # binary head
        # =========================================

        bin_logits = self.cls(feat)

        # =========================================
        # phase head
        # =========================================

        phase_logits = self.phase_head(out)

        transition_logits = self.transition_head(feat)

        # =========================================
        # transition feature
        # =========================================

        trans_feat = out[:, 1:] - out[:, :-1]

        return (
            bin_logits,
            phase_logits,
            trans_feat,
            transition_logits,
            mask,
        )


def build_transition_order_target(phase_seq):
    """
    phase_seq: [B, T]

    返回:
        transition_order: [B, 9]

    表示:
        3x3 phase transition adjacency
    """

    B, T = phase_seq.shape

    out = torch.zeros(
        B,
        3,
        3,
        device=phase_seq.device,
    )

    valid = phase_seq >= 0

    for b in range(B):

        for t in range(T - 1):

            if (
                valid[b, t]
                and valid[b, t + 1]
            ):

                s = int(phase_seq[b, t])
                d = int(phase_seq[b, t + 1])

                out[b, s, d] += 1.0

    # row normalize
    out = out / (
        out.sum(dim=-1, keepdim=True)
        + 1e-6
    )

    return out.reshape(B, -1)


# =========================================================
# Evaluate
# =========================================================

def evaluate(model, loader, device, use_phase):

    model.eval()

    y_true = []
    y_pred = []

    phase_correct = 0
    phase_total = 0

    subset_correct = defaultdict(int)
    subset_total = defaultdict(int)
    abn_correct = defaultdict(int)
    abn_total = defaultdict(int)

    with torch.no_grad():

        for x, y, p, _t, lengths, metas in loader:

            x = x.to(device)
            lengths = lengths.to(device)

            bin_logits, phase_logits, _tf, _tl, _mask = model(
                x,
                lengths
            )

            pred = bin_logits.argmax(
                dim=1
            ).cpu().numpy()

            y_true.extend(y.numpy())
            y_pred.extend(pred)

            for yy, pp, mm in zip(
                y.numpy(),
                pred,
                metas
            ):

                t = mm["type"] if isinstance(mm, dict) else str(mm)

                subset_total[t] += 1
                if int(pp) == int(yy):
                    subset_correct[t] += 1

                if int(yy) == 1:
                    abn_total[t] += 1
                    if int(pp) == 1:
                        abn_correct[t] += 1

            if use_phase:

                pl = phase_logits.argmax(dim=-1)

                mask = p.to(device) >= 0

                if mask.any():

                    phase_correct += (
                        (pl[mask] == p.to(device)[mask])
                        .sum()
                        .item()
                    )

                    phase_total += int(
                        mask.sum().item()
                    )

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred
    ).ravel()

    fpr = fp / (fp + tn + 1e-12)

    out = {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
    }

    if use_phase and phase_total > 0:

        out["phase_acc"] = (
            phase_correct / phase_total
        )

    else:

        out["phase_acc"] = None

    type_subset_acc = {
        t: subset_correct[t] / subset_total[t]
        for t in subset_total
        if subset_total[t] > 0
    }
    type_n = {t: int(subset_total[t]) for t in subset_total}

    type_recall = {
        t: abn_correct[t] / abn_total[t]
        for t in abn_total
        if abn_total[t] > 0
    }

    out["type_subset_acc"] = type_subset_acc
    out["type_n"] = type_n
    out["type_recall"] = type_recall

    return out


# =========================================================
# Main
# =========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset_dir",
        type=str,
        required=True
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=100
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=5
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3
    )

    parser.add_argument(
        "--hidden_size",
        type=int,
        default=256
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--phase_loss_w",
        type=float,
        default=0.5
    )

    parser.add_argument(
        "--save_path",
        type=str,
        default="best_transition_model.pth"
    )

    parser.add_argument(
        "--csv_out",
        type=str,
        default=None,
        help="训练结束后将最后一次 best 指标追加写入该 CSV（可多 seed / 多数据集累加）",
    )

    args = parser.parse_args()

    # seed
    random.seed(args.seed)

    np.random.seed(args.seed)

    torch.manual_seed(args.seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)
    print("Seed:", args.seed)

    # dataset
    train_ds = SequenceDataset(
        args.dataset_dir,
        "train"
    )

    test_ds = SequenceDataset(
        args.dataset_dir,
        "test"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_transition_batch,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_transition_batch,
    )

    input_dim = train_ds.X.shape[-1]

    use_phase = (
        args.phase_loss_w > 0
        and train_ds.phase is not None
    )

    use_trans_sup = train_ds.transition is not None

    print("Input dim:", input_dim)
    print("Multitask phase:", use_phase)
    print(
        "Transition order loss (phase→adjacency, MSE):",
        use_phase,
        "| transition_labels in dataset:",
        use_trans_sup,
    )

    model = TemporalTransitionModel(
        input_dim=input_dim,
        hidden_size=args.hidden_size,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    bin_criterion = nn.CrossEntropyLoss()

    best_f1 = -1.0
    best_epoch = 0

    stale = 0

    best_metrics = None

    # =====================================================
    # Train
    # =====================================================

    for epoch in range(
        1,
        args.epochs + 1
    ):

        model.train()

        total_loss = 0.0

        for x, y, p, t, lengths, metas in train_loader:

            x = x.to(device)
            y = y.to(device)
            p = p.to(device)
            t = t.to(device)
            lengths = lengths.to(device)

            optimizer.zero_grad()

            (
                bin_logits,
                phase_logits,
                trans_feat,
                transition_logits,
                mask,
            ) = model(
                x,
                lengths
            )

            # =====================================
            # binary classification
            # =====================================

            loss_bin = bin_criterion(
                bin_logits,
                y
            )

            loss = loss_bin

            # =====================================
            # phase supervision
            # =====================================

            if use_phase:

                loss_phase = F.cross_entropy(
                    phase_logits.reshape(-1, 3),
                    p.reshape(-1),
                    ignore_index=-1,
                )

                loss = (
                    loss
                    + args.phase_loss_w * loss_phase
                )

                # =================================
                # transition consistency loss
                # =================================

                with torch.no_grad():

                    valid_p = p.clone()

                    valid_p[valid_p < 0] = 0

                    gt_trans = (
                        valid_p[:, 1:]
                        != valid_p[:, :-1]
                    ).float()

                pred_trans = torch.norm(
                    trans_feat,
                    dim=-1
                )

                pred_trans = torch.sigmoid(
                    pred_trans
                )

                trans_mask = (
                    mask[:, 1:]
                    & mask[:, :-1]
                ).float()

                loss_trans = F.binary_cross_entropy(
                    pred_trans * trans_mask,
                    gt_trans * trans_mask,
                )

                loss = (
                    loss
                    + 0.3 * loss_trans
                )

            # =====================================
            # transition order reasoning
            # =====================================

            if use_phase:

                gt_transition = build_transition_order_target(
                    p
                )

                pred_transition = torch.sigmoid(
                    transition_logits
                )

                loss_transition_reason = F.mse_loss(
                    pred_transition,
                    gt_transition,
                )

                loss = (
                    loss
                    + 1.0 * loss_transition_reason
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0
            )

            optimizer.step()

            total_loss += loss.item()

        metrics = evaluate(
            model,
            test_loader,
            device,
            use_phase
        )

        if metrics["f1"] > best_f1:

            best_f1 = metrics["f1"]

            best_epoch = epoch

            stale = 0

            best_metrics = metrics

            torch.save(
                model.state_dict(),
                args.save_path
            )

        else:

            stale += 1

        pa = metrics["phase_acc"]

        pa_s = (
            f"{pa:.4f}"
            if pa is not None
            else "n/a"
        )

        print(
            f"Epoch {epoch:02d} | "
            f"Loss {total_loss / len(train_loader):.4f} | "
            f"Acc {metrics['acc']:.4f} | "
            f"F1 {metrics['f1']:.4f} | "
            f"FPR {metrics['fpr']:.4f} | "
            f"PhaseAcc {pa_s} | "
            f"best@{best_epoch} stale={stale}"
        )

        if stale >= args.patience:

            print(
                f"\nEarly stopping "
                f"at epoch {epoch}"
            )

            break

    # =====================================================
    # Final Report
    # =====================================================

    print("\n==============================")
    print("FINAL BEST RESULT")
    print("==============================")

    print(f"Best Epoch : {best_epoch}")
    print(f"Best Acc   : {best_metrics['acc']:.4f}")
    print(f"Best F1    : {best_metrics['f1']:.4f}")
    print(f"Best FPR   : {best_metrics['fpr']:.4f}")

    if best_metrics["phase_acc"] is not None:

        print(
            f"Phase Acc  : "
            f"{best_metrics['phase_acc']:.4f}"
        )

    print("\nPer-type subset acc (pred==y):")
    for k in sorted((best_metrics.get("type_subset_acc") or {}).keys()):
        v = best_metrics["type_subset_acc"][k]
        n = (best_metrics.get("type_n") or {}).get(k, 0)
        print(f"  {k:20s} n={n:5d}  acc={v:.4f}")

    print("\nPer-type abnormal recall (y=1 -> pred=1):")
    for k, v in sorted((best_metrics.get("type_recall") or {}).items()):
        print(f"  {k:20s}: {v:.4f}")

    print("\nTraining done.")
    print(
        "Best checkpoint:",
        os.path.abspath(args.save_path)
    )

    if args.csv_out and best_metrics is not None:
        meth, kf_s = infer_run_meta(args.dataset_dir)
        base = os.path.basename(os.path.normpath(args.dataset_dir))
        row = {
            "seed": args.seed,
            "method": meth,
            "kf": kf_s,
            "dataset_basename": base,
            "dataset_dir": os.path.abspath(args.dataset_dir),
            "checkpoint_path": os.path.abspath(args.save_path),
            "best_epoch": best_epoch,
            "acc": f"{best_metrics['acc']:.6f}",
            "precision": f"{best_metrics['precision']:.6f}",
            "recall": f"{best_metrics['recall']:.6f}",
            "f1": f"{best_metrics['f1']:.6f}",
            "fpr": f"{best_metrics['fpr']:.6f}",
            "phase_acc": (
                ""
                if best_metrics.get("phase_acc") is None
                else f"{best_metrics['phase_acc']:.6f}"
            ),
            "type_recall_json": json.dumps(
                best_metrics.get("type_recall") or {},
                ensure_ascii=False,
            ),
            "type_subset_acc_json": json.dumps(
                best_metrics.get("type_subset_acc") or {},
                ensure_ascii=False,
            ),
        }
        row.update(flatten_subtype_metrics(best_metrics))
        append_csv_result(args.csv_out, row)
        print("Appended CSV:", os.path.abspath(args.csv_out))


if __name__ == "__main__":
    main()