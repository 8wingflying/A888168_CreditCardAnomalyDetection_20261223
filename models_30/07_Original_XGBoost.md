# 模型 #07：極限梯度提升樹（XGBoost） × 原始資料（無過採樣）

- **模型編號**：`#07 / 30`（全場 PR-AUC 排名：**第 9 名**）
- **演算法家族**：梯度提升樹（GBDT）
- **演算法說明**：採用 Histogram 加速與 L1/L2 正則化之梯度提升樹，在速度與精準度間表現均衡。
- **取樣策略（`Original`）**：維持訓練集原始極端不平衡分布（227,845 筆：正常 227,451 / 詐欺 394，詐欺率 0.1729%），不額外生成合成樣本。
- **對應程式檔**：[`07_Original_XGBoost.py`](07_Original_XGBoost.py)

---

## 實測評估結果（測試集 56,962 筆｜真實詐欺 98 筆）

| PR-AUC | ROC-AUC | F1 | Precision | Recall | MCC | Accuracy | TP | FP | FN | TN | 訓練秒數 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.8443** | 0.9611 | 0.8571 | 0.9286 | 0.7959 | 0.8595 | 0.99954 | 78 | 6 | 20 | 56858 | 1.50s |

> **表現分析**：在原始不平衡分布下，本模型於 30 支演算法中 PR-AUC 排名 **第 9 名**（`0.8443`），在 56,962 筆測試交易中成功抓出 **78 / 98** 筆詐欺，誤報 **6** 筆。

---

## 獨立執行方式與完整程式碼

```bash
python 07_Original_XGBoost.py
```

```python
"""
Model #07: XGBoost (Original)
Credit Card Fraud / Anomaly Detection — Standalone Training & Evaluation Script
"""

import time
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def main():
    # 1. 讀取資料並進行 80/20 分層切分（防資料洩漏）
    df = pd.read_csv(r"D:\A888168_AGY\creditcard.csv")
    X = df.drop(columns=["Class"]).values.astype(np.float32)
    y = df["Class"].values.astype(np.int32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 2. 僅在訓練集擬合 StandardScaler
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train).astype(np.float32)
    X_test_sc = scaler.transform(X_test).astype(np.float32)

    # 3. 取樣策略：Original（僅套用於訓練集）
    X_tr, y_tr = X_train_sc, y_train

    # 4. 訓練模型：XGBoost
    clf = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method='hist', n_jobs=-1, random_state=42, eval_metric='logloss')
    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr)
    train_sec = time.perf_counter() - t0

    # 5. 於真實不平衡測試集進行評估
    y_pred = clf.predict(X_test_sc)
    y_score = clf.predict_proba(X_test_sc)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(f"=== Model #07: XGBoost (Original) ===")
    print(f"Train samples : {len(y_tr):,} (pos={int(y_tr.sum()):,})")
    print(f"Train time    : {train_sec:.2f}s")
    print(f"PR-AUC        : {average_precision_score(y_test, y_score):.4f}")
    print(f"ROC-AUC       : {roc_auc_score(y_test, y_score):.4f}")
    print(f"F1-Score      : {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Precision     : {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Recall        : {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"MCC           : {matthews_corrcoef(y_test, y_pred):.4f}")
    print(f"Accuracy      : {accuracy_score(y_test, y_pred):.5f}")
    print(f"Confusion Mat : TP={tp}, FP={fp}, FN={fn}, TN={tn}")


if __name__ == "__main__":
    main()
```
