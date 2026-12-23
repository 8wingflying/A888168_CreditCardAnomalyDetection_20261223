# 01. 邏輯迴歸（Logistic Regression）

- **演算法類別**：線性機率分類器
- **核心原理**：透過線性組合輸入特徵並套用 Sigmoid 函數輸出異常機率（0～1），結構簡單、訓練極快且具備高度可解釋性。
- **主要優點**：訓練速度極快（<1 秒）、權重係數可直接解釋各特徵對詐欺的影響方向、輸出機率校準良好。
- **主要限制**：僅能學習線性決策邊界；搭配 1:1 過採樣（SMOTE/ADASYN）時截距劇烈偏移，容易造成大量誤報（FP）。

---

## 本專案實測表現（creditcard.csv）

| 取樣策略 | PR-AUC | ROC-AUC | F1 | Precision | Recall | MCC | TP / FP / FN | 訓練時間 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `Original` | **0.7413** | 0.9608 | 0.7168 | 0.8267 | 0.6327 | 0.7228 | 62 / 13 / 36 | 0.14s |
| `SMOTE` | 0.7297 | 0.9710 | 0.1087 | 0.0578 | 0.9184 | 0.2268 | 90 / 1468 / 8 | 0.62s |
| `ADASYN` | 0.6677 | 0.9733 | 0.0366 | 0.0187 | 0.9184 | 0.1244 | 90 / 4731 / 8 | 1.02s |

> **實測小結**：原始資料下 F1 達 `0.7168` 且誤報僅 13 筆；SMOTE 與 ADASYN 雖將 Recall 拉升至 `0.9184`，但 FP 暴增至 1,468 / 4,731 筆。  
> **調校建議**：若欲提升召回率，建議優先調整分類閾值或使用 `class_weight='balanced'`，避免對線性模型直接套用 1:1 ADASYN。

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
from sklearn.linear_model import LogisticRegression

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

# 4. 訓練與評估 LogisticRegression
for samp, (X_tr, y_tr) in datasets.items():
    clf = LogisticRegression(max_iter=500, random_state=42)
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_test_sc)
    y_score = clf.predict_proba(X_test_sc)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(
        f"[LogisticRegression | {samp:8s}] "
        f"PR-AUC={average_precision_score(y_test, y_score):.4f} | "
        f"ROC-AUC={roc_auc_score(y_test, y_score):.4f} | "
        f"F1={f1_score(y_test, y_pred):.4f} | "
        f"P={precision_score(y_test, y_pred):.4f} | "
        f"R={recall_score(y_test, y_pred):.4f} | "
        f"TP={tp} FP={fp} FN={fn}"
    )
```
