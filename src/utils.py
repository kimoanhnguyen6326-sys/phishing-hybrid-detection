"""
utils.py
--------
Các hàm tiện ích: load dataset, đánh giá model, vẽ biểu đồ.
"""

import os
import numpy as np
import pandas as pd

# FIX: matplotlib.use('Agg') phải gọi TRƯỚC import pyplot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, ConfusionMatrixDisplay
)


# ═══════════════════════════════════════════════════════════════════════════════
#  1. LOAD DATASET
# ═══════════════════════════════════════════════════════════════════════════════

def _normalize_urls(df: pd.DataFrame) -> pd.DataFrame:
    """
    FIX QUAN TRỌNG: 71.1% URL trong malicious_phish.csv không có scheme.
    urlparse() trả về netloc='' nếu thiếu 'http://' → tất cả features sai.
    """
    df['url'] = df['url'].apply(
        lambda u: u if str(u).startswith(('http://', 'https://')) else 'http://' + str(u)
    )
    return df


def load_iscx_dataset(csv_path: str) -> pd.DataFrame:
    """
    Load và chuẩn hóa dataset dạng ISCX (url, type).

    Nhị phân hóa: benign=0, phishing/malware/defacement=1.
    Tự động xử lý URL thiếu scheme.

    Returns:
        DataFrame với 2 cột: 'url' (str), 'label' (int 0/1)
    """
    df = pd.read_csv(csv_path)

    url_col  = next((c for c in df.columns if c.lower() == 'url'),  None)
    type_col = next((c for c in df.columns if c.lower() in ['type', 'label', 'class']), None)

    if url_col is None or type_col is None:
        raise ValueError(f"Không tìm thấy cột url/type. Columns: {list(df.columns)}")

    df = df[[url_col, type_col]].rename(columns={url_col: 'url', type_col: 'type'})
    df = df.dropna()

    # FIX: xóa duplicate trước khi normalize để tiết kiệm thời gian
    before = len(df)
    df = df.drop_duplicates(subset='url').reset_index(drop=True)
    print(f"[Dataset] Đã xóa {before - len(df):,} URL trùng lặp")

    # Chuẩn hóa scheme
    df = _normalize_urls(df)

    # Nhị phân hóa nhãn
    df['label'] = (df['type'].str.lower().str.strip() != 'benign').astype(int)
    df = df[['url', 'label']]

    n_legit    = (df['label'] == 0).sum()
    n_phishing = (df['label'] == 1).sum()
    print(f"[Dataset] Tổng: {len(df):,} | Legit: {n_legit:,} | Phishing/Mal: {n_phishing:,}")
    return df


def load_custom_dataset(csv_path: str,
                        url_col: str = 'url',
                        label_col: str = 'label') -> pd.DataFrame:
    """
    Load dataset tùy chỉnh. Nhãn: 0=legit, 1=phishing.
    """
    df = pd.read_csv(csv_path)
    df = df[[url_col, label_col]].rename(columns={url_col: 'url', label_col: 'label'})
    df = df.dropna().drop_duplicates(subset='url').reset_index(drop=True)
    df = _normalize_urls(df)
    print(f"[Dataset] Custom: {len(df):,} | Legit: {(df.label==0).sum():,} | Phishing: {(df.label==1).sum():,}")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  2. ĐÁNH GIÁ MODEL
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_model(model_name: str,
                   y_true: np.ndarray,
                   y_pred: np.ndarray,
                   y_prob: np.ndarray = None,
                   train_time: float = 0.0,
                   test_time: float = 0.0) -> dict:
    """
    Tính đầy đủ metrics.

    Args:
        model_name: Tên model để hiển thị
        y_true    : Nhãn thật (0/1)
        y_pred    : Nhãn dự đoán (0/1)
        y_prob    : Xác suất dự đoán — FIX: thêm tham số này để tính ROC-AUC
        train_time: Thời gian train (giây)
        test_time : Thời gian inference (giây)

    Returns:
        dict chứa tất cả metrics
    """
    result = {
        'classifier': model_name,
        'train_time': round(train_time, 3),
        'test_time' : round(test_time,  4),
        'accuracy'  : round(accuracy_score(y_true, y_pred),                   6),
        'precision' : round(precision_score(y_true, y_pred, zero_division=0), 6),
        'recall'    : round(recall_score(y_true, y_pred,    zero_division=0), 6),
        'f1'        : round(f1_score(y_true, y_pred,        zero_division=0), 6),
    }
    # FIX: tính ROC-AUC nếu có xác suất
    if y_prob is not None:
        try:
            result['roc_auc'] = round(roc_auc_score(y_true, y_prob), 6)
        except Exception:
            result['roc_auc'] = None

    return result


def print_results_table(results_list: list):
    """In bảng kết quả so sánh các model."""
    header = (f"{'Classifier':<28} | {'Train(s)':>9} | {'Test(s)':>9} | "
              f"{'Accuracy':>10} | {'Precision':>10} | {'Recall':>8} | {'F1':>10}")
    sep = "=" * len(header)
    print("\n" + sep)
    print("CLASSIFICATION RESULTS")
    print(sep)
    print(header)
    print("-" * len(header))
    for r in results_list:
        auc_str = f" | AUC: {r['roc_auc']:.4f}" if r.get('roc_auc') else ""
        print(f"{r['classifier']:<28} | {r['train_time']:>9.3f} | {r['test_time']:>9.4f} | "
              f"{r['accuracy']:>10.6f} | {r['precision']:>10.6f} | "
              f"{r['recall']:>8.6f} | {r['f1']:>10.6f}{auc_str}")
    print(sep + "\n")


# ═══════════════════════════════════════════════════════════════════════════════
#  3. VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          title: str = "Confusion Matrix",
                          save_path: str = None):
    """Vẽ confusion matrix dạng heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(cm, display_labels=['Legit', 'Phishing'])
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(title, fontsize=13)

    # Thêm metrics nhỏ bên dưới
    tn, fp, fn, tp = cm.ravel()
    acc = (tn + tp) / cm.sum()
    f1  = 2*tp / (2*tp + fp + fn) if (2*tp + fp + fn) > 0 else 0
    ax.set_xlabel(f"Predicted\nAcc={acc:.4f}  F1={f1:.4f}", fontsize=10)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Plot] Saved: {save_path}")
    plt.close()


def plot_training_history(history, save_path: str = None):
    """Vẽ loss và accuracy theo epoch."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history.history['loss']) + 1)

    ax1.plot(epochs, history.history['loss'],     'b-o', ms=3, label='Train Loss')
    ax1.plot(epochs, history.history['val_loss'], 'r-o', ms=3, label='Val Loss')
    best_ep = int(np.argmin(history.history['val_loss'])) + 1
    ax1.axvline(best_ep, color='green', ls='--', alpha=0.6, label=f'Best epoch {best_ep}')
    ax1.set_title('Loss'); ax1.set_xlabel('Epoch'); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, history.history['accuracy'],     'b-o', ms=3, label='Train Acc')
    ax2.plot(epochs, history.history['val_accuracy'], 'r-o', ms=3, label='Val Acc')
    ax2.set_title('Accuracy'); ax2.set_xlabel('Epoch'); ax2.legend(); ax2.grid(alpha=0.3)

    plt.suptitle('Hybrid Bi-LSTM + XGBoost — Training History', fontsize=12)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Plot] Saved: {save_path}")
    plt.close()


def plot_feature_importance(importance_dict: dict, save_path: str = None):
    """Vẽ feature importance của XGBoost branch."""
    if not importance_dict:
        return
    names  = list(importance_dict.keys())
    values = list(importance_dict.values())

    fig, ax = plt.subplots(figsize=(9, max(5, len(names) * 0.45)))
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.85, len(names)))[::-1]
    bars = ax.barh(range(len(names)), values, color=colors, edgecolor='white')
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', ha='left', fontsize=9)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel('Feature Importance (XGBoost gain)')
    ax.set_title('XGBoost Branch — Feature Importance')
    ax.grid(axis='x', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Plot] Saved: {save_path}")
    plt.close()
train_set = set(X_train)
test_set = set(X_test)

print(
    "Intersection:",
    len(train_set.intersection(test_set))
)