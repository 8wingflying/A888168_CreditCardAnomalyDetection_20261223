# 模型 #11：邏輯迴歸（Logistic Regression） × SMOTE 合成少數過採樣

- **模型編號**：`#11 / 30`（全場 PR-AUC 排名：**第 21 名**）
- **演算法家族**：線性機率分類器
- **演算法說明**：以線性加權組合搭配 Sigmoid 函數預測詐欺機率，訓練極快且係數具備可解釋性。
- **取樣策略（`SMOTE`）**：僅於訓練集使用 k 近鄰線性插值生成合成詐欺樣本（擴增至 454,902 筆，正負 1:1 平衡），測試集保持原分布不變。
- **對應程式檔**：[`11_SMOTE_LogisticRegression.py`](11_SMOTE_LogisticRegression.py)

---

## 實測評估結果（測試集 56,962 筆｜真實詐欺 98 筆）

| PR-AUC | ROC-AUC | F1 | Precision | Recall | MCC | Accuracy | TP | FP | FN | TN | 訓練秒數 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.7297** | 0.9710 | 0.1087 | 0.0578 | 0.9184 | 0.2268 | 0.97409 | 90 | 1468 | 8 | 55396 | 0.62s |

> **表現分析**：相較於 `LogisticRegression (Original)`，套用 **SMOTE** 後：PR-AUC 變化 `-0.0115`（`0.7413 → 0.7297`）、Recall 變化 `+0.2857`（`0.6327 → 0.9184`）、誤報 FP 變化 `+1,455` 筆（`13 → 1,468`），全場 PR-AUC 排名 **第 21 名**。

---

## 獨立執行方式與完整程式碼

```bash
python 11_SMOTE_LogisticRegression.py
```

```python
"""
Model #11: LogisticRegression (SMOTE)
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
from sklearn.linear_model import LogisticRegression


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

    # 4. 訓練模型：LogisticRegression
    clf = LogisticRegression(max_iter=500, random_state=42)
    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr)
    train_sec = time.perf_counter() - t0

    # 5. 於真實不平衡測試集進行評估
    y_pred = clf.predict(X_test_sc)
    y_score = clf.predict_proba(X_test_sc)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(f"=== Model #11: LogisticRegression (SMOTE) ===")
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
