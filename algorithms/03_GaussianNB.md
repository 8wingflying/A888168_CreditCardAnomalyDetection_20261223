# 03. 高斯貝氏分類器（Gaussian Naive Bayes）

- **演算法類別**：生成式機率模型
- **核心原理**：假設各特徵在給定類別下彼此條件獨立且服從常態（高斯）分布，透過貝氏定理直接計算後驗機率。
- **主要優點**：幾乎零訓練時間（0.05 秒）、完全無需超參數調整、原始資料即可達到近 85% 的詐欺召回率（Recall）。
- **主要限制**：異常交易常呈高度偏態與多峰分布，高斯假設失靈導致極大量誤報（FP 破千），PR-AUC 在三種取樣下皆僅約 0.06。

---

## 本專案實測表現（creditcard.csv）

| 取樣策略 | PR-AUC | ROC-AUC | F1 | Precision | Recall | MCC | TP / FP / FN | 訓練時間 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `Original` | **0.0680** | 0.9618 | 0.1099 | 0.0587 | 0.8469 | 0.2194 | 83 / 1330 / 15 | 0.05s |
| `SMOTE` | 0.0651 | 0.9623 | 0.1055 | 0.0561 | 0.8776 | 0.2183 | 86 / 1446 / 12 | 0.10s |
| `ADASYN` | 0.0587 | 0.9609 | 0.0678 | 0.0353 | 0.8878 | 0.1722 | 87 / 2380 / 11 | 0.14s |

> **實測小結**：三種取樣策略之 ROC-AUC 看似高達 `0.96`，但 PR-AUC 僅 `0.0587–0.0680`，是最典型的 ROC-AUC 虛高案例。  
> **調校建議**：不建議作為信用卡詐欺偵測主力模型，僅適合做為超快速基線（Baseline）或粗篩參考。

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
from sklearn.naive_bayes import GaussianNB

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

# 4. 訓練與評估 GaussianNB
for samp, (X_tr, y_tr) in datasets.items():
    clf = GaussianNB()
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_test_sc)
    y_score = clf.predict_proba(X_test_sc)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(
        f"[GaussianNB | {samp:8s}] "
        f"PR-AUC={average_precision_score(y_test, y_score):.4f} | "
        f"ROC-AUC={roc_auc_score(y_test, y_score):.4f} | "
        f"F1={f1_score(y_test, y_pred):.4f} | "
        f"P={precision_score(y_test, y_pred):.4f} | "
        f"R={recall_score(y_test, y_pred):.4f} | "
        f"TP={tp} FP={fp} FN={fn}"
    )
```
