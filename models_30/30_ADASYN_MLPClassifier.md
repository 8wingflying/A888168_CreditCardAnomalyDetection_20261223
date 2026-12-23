# 模型 #30：多層感知器神經網路（MLPClassifier） × ADASYN 自適應合成過採樣

- **模型編號**：`#30 / 30`（全場 PR-AUC 排名：**第 15 名**）
- **演算法家族**：深度學習神經網路
- **演算法說明**：雙隱藏層 (64, 32) 前饋神經網路，搭配 early_stopping 學習複雜非線性詐欺特徵。
- **取樣策略（`ADASYN`）**：僅於訓練集針對「較難分類的邊界詐欺樣本」按密度自適應生成更多合成點（擴增至 454,908 筆，正負 1:1 平衡），測試集保持原分布不變。
- **對應程式檔**：[`30_ADASYN_MLPClassifier.py`](30_ADASYN_MLPClassifier.py)

---

## 實測評估結果（測試集 56,962 筆｜真實詐欺 98 筆）

| PR-AUC | ROC-AUC | F1 | Precision | Recall | MCC | Accuracy | TP | FP | FN | TN | 訓練秒數 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.7772** | 0.9613 | 0.6581 | 0.5662 | 0.7857 | 0.6663 | 0.99860 | 77 | 59 | 21 | 56805 | 18.11s |

> **表現分析**：相較於 `MLPClassifier (Original)`，套用 **ADASYN** 後：PR-AUC 變化 `-0.0792`（`0.8564 → 0.7772`）、Recall 變化 `-0.0714`（`0.8571 → 0.7857`）、誤報 FP 變化 `+36` 筆（`23 → 59`），全場 PR-AUC 排名 **第 15 名**。

---

## 獨立執行方式與完整程式碼

```bash
python 30_ADASYN_MLPClassifier.py
```

```python
"""
Model #30: MLPClassifier (ADASYN)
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
from sklearn.neural_network import MLPClassifier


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

    # 4. 訓練模型：MLPClassifier
    clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=30, early_stopping=True, batch_size=512, random_state=42)
    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr)
    train_sec = time.perf_counter() - t0

    # 5. 於真實不平衡測試集進行評估
    y_pred = clf.predict(X_test_sc)
    y_score = clf.predict_proba(X_test_sc)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(f"=== Model #30: MLPClassifier (ADASYN) ===")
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
