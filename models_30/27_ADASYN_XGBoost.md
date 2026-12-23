# 模型 #27：極限梯度提升樹（XGBoost） × ADASYN 自適應合成過採樣

- **模型編號**：`#27 / 30`（全場 PR-AUC 排名：**第 10 名**）
- **演算法家族**：梯度提升樹（GBDT）
- **演算法說明**：採用 Histogram 加速與 L1/L2 正則化之梯度提升樹，在速度與精準度間表現均衡。
- **取樣策略（`ADASYN`）**：僅於訓練集針對「較難分類的邊界詐欺樣本」按密度自適應生成更多合成點（擴增至 454,908 筆，正負 1:1 平衡），測試集保持原分布不變。
- **對應程式檔**：[`27_ADASYN_XGBoost.py`](27_ADASYN_XGBoost.py)

---

## 實測評估結果（測試集 56,962 筆｜真實詐欺 98 筆）

| PR-AUC | ROC-AUC | F1 | Precision | Recall | MCC | Accuracy | TP | FP | FN | TN | 訓練秒數 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.8403** | 0.9773 | 0.6406 | 0.5190 | 0.8367 | 0.6583 | 0.99838 | 82 | 76 | 16 | 56788 | 7.38s |

> **表現分析**：相較於 `XGBoost (Original)`，套用 **ADASYN** 後：PR-AUC 變化 `-0.0040`（`0.8443 → 0.8403`）、Recall 變化 `+0.0408`（`0.7959 → 0.8367`）、誤報 FP 變化 `+70` 筆（`6 → 76`），全場 PR-AUC 排名 **第 10 名**。

---

## 獨立執行方式與完整程式碼

```bash
python 27_ADASYN_XGBoost.py
```

```python
"""
Model #27: XGBoost (ADASYN)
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
from imblearn.over_sampling import ADASYN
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

    # 3. 取樣策略：ADASYN（僅套用於訓練集）
    X_tr, y_tr = ADASYN(random_state=42).fit_resample(X_train_sc, y_train)

    # 4. 訓練模型：XGBoost
    clf = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method='hist', n_jobs=-1, random_state=42, eval_metric='logloss')
    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr)
    train_sec = time.perf_counter() - t0

    # 5. 於真實不平衡測試集進行評估
    y_pred = clf.predict(X_test_sc)
    y_score = clf.predict_proba(X_test_sc)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(f"=== Model #27: XGBoost (ADASYN) ===")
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
