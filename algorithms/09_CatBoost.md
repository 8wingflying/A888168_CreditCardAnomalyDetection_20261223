# 09. 類別提升樹（CatBoost Classifier）

- **演算法類別**：梯度提升樹（GBDT）
- **核心原理**：Yandex 開發的梯度提升樹框架，採用對稱樹（Oblivious Trees）與有序提升（Ordered Boosting）機制，天生具備強大正則化效果，極少需大幅調參即可取得頂尖成效。
- **主要優點**：奪得本實驗全場最高 **PR-AUC（`0.8783`）**、原始資料下 Precision 高達 `0.9518`（FP 僅 4 筆）、三種取樣策略 PR-AUC 皆穩定超過 `0.833`。
- **主要限制**：相較 XGBoost / LightGBM，在 45 萬筆資料上 CPU 訓練耗時略長（SMOTE 7.59 秒、ADASYN 19.73 秒）。

---

## 本專案實測表現（creditcard.csv）

| 取樣策略 | PR-AUC | ROC-AUC | F1 | Precision | Recall | MCC | TP / FP / FN | 訓練時間 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `Original` | **0.8783** | 0.9802 | 0.8729 | 0.9518 | 0.8061 | 0.8757 | 79 / 4 / 19 | 4.68s |
| `SMOTE` | 0.8534 | 0.9776 | 0.6827 | 0.5629 | 0.8673 | 0.6981 | 85 / 66 / 13 | 7.59s |
| `ADASYN` | 0.8335 | 0.9798 | 0.6171 | 0.4854 | 0.8469 | 0.6404 | 83 / 88 / 15 | 19.73s |

> **實測小結**：原始資料以 `PR-AUC=0.8783`、`ROC-AUC=0.9802`、`F1=0.8729` 位居 30 模型總排名第 1。  
> **調校建議**：本實驗 PR-AUC 冠軍，建議作為金融風控首選模型，可進一步搭配 `auto_class_weights='Balanced'` 或閾值調整最佳化收益。

---

## 精簡可執行程式碼（Original / SMOTE / ADASYN）

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score, roc_auc_score, f1_score,
    precision_score, recall_score, confusion_matrix
)
from imblearn.over_sampling import SMOTE, ADASYN
from catboost import CatBoostClassifier

# 1. 讀取資料並進行 80/20 分層切分（嚴格防止資料洩漏）
df = pd.read_csv(r"D:\A888168_AGY\creditcard.csv")
X = df.drop(columns=["Class"]).values.astype(np.float32)
y = df["Class"].values.astype(np.int32)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. 僅以訓練集擬合標準化器
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train).astype(np.float32)
X_test_sc = scaler.transform(X_test).astype(np.float32)

# 3. 建立三種訓練資料集（Original / SMOTE / ADASYN）
datasets = {
    "Original": (X_train_sc, y_train),
    "SMOTE": SMOTE(random_state=42).fit_resample(X_train_sc, y_train),
    "ADASYN": ADASYN(random_state=42).fit_resample(X_train_sc, y_train),
}

# 4. 訓練與評估 CatBoost
for samp, (X_tr, y_tr) in datasets.items():
    clf = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1, thread_count=-1, random_seed=42, verbose=0)
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_test_sc)
    y_score = clf.predict_proba(X_test_sc)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(
        f"[CatBoost | {samp:8s}] "
        f"PR-AUC={average_precision_score(y_test, y_score):.4f} | "
        f"ROC-AUC={roc_auc_score(y_test, y_score):.4f} | "
        f"F1={f1_score(y_test, y_pred):.4f} | "
        f"P={precision_score(y_test, y_pred):.4f} | "
        f"R={recall_score(y_test, y_pred):.4f} | "
        f"TP={tp} FP={fp} FN={fn}"
    )
```
