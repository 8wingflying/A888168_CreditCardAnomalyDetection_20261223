# 模型 #13：高斯貝氏分類器（GaussianNB） × SMOTE 合成少數過採樣

- **模型編號**：`#13 / 30`（全場 PR-AUC 排名：**第 29 名**）
- **演算法家族**：生成式機率模型
- **演算法說明**：假設各特徵條件獨立且服從高斯分布，透過貝氏定理快速估算異常後驗機率。
- **取樣策略（`SMOTE`）**：僅於訓練集使用 k 近鄰線性插值生成合成詐欺樣本（擴增至 454,902 筆，正負 1:1 平衡），測試集保持原分布不變。
- **對應程式檔**：[`13_SMOTE_GaussianNB.py`](13_SMOTE_GaussianNB.py)

---

## 實測評估結果（測試集 56,962 筆｜真實詐欺 98 筆）

| PR-AUC | ROC-AUC | F1 | Precision | Recall | MCC | Accuracy | TP | FP | FN | TN | 訓練秒數 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.0651** | 0.9623 | 0.1055 | 0.0561 | 0.8776 | 0.2183 | 0.97440 | 86 | 1446 | 12 | 55418 | 0.10s |

> **表現分析**：相較於 `GaussianNB (Original)`，套用 **SMOTE** 後：PR-AUC 變化 `-0.0029`（`0.0680 → 0.0651`）、Recall 變化 `+0.0306`（`0.8469 → 0.8776`）、誤報 FP 變化 `+116` 筆（`1,330 → 1,446`），全場 PR-AUC 排名 **第 29 名**。

---

## 獨立執行方式與完整程式碼

```bash
python 13_SMOTE_GaussianNB.py
```

```python
"""
Model #13: GaussianNB (SMOTE)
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
from imblearn.over_sampling import SMOTE
from sklearn.naive_bayes import GaussianNB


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

    # 3. 取樣策略：SMOTE（僅套用於訓練集）
    X_tr, y_tr = SMOTE(random_state=42).fit_resample(X_train_sc, y_train)

    # 4. 訓練模型：GaussianNB
    clf = GaussianNB()
    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr)
    train_sec = time.perf_counter() - t0

    # 5. 於真實不平衡測試集進行評估
    y_pred = clf.predict(X_test_sc)
    y_score = clf.predict_proba(X_test_sc)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(f"=== Model #13: GaussianNB (SMOTE) ===")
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
