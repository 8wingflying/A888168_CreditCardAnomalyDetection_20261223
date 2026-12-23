# 04. 決策樹（Decision Tree Classifier）

- **演算法類別**：單一樹狀模型
- **核心原理**：以遞迴方式挑選最能降低不純度（Gini / Entropy）的特徵門檻進行切分，形成直覺的 if-else 規則樹。
- **主要優點**：完全可解釋（規則可視化供風控稽核）、可捕捉非線性交互關係、原始資料下 F1 達 `0.8022`。
- **主要限制**：單棵樹方差高且容易對合成過採樣樣本過擬合，在 SMOTE/ADASYN 下 PR-AUC 明顯崩跌。

---

## 本專案實測表現（creditcard.csv）

| 取樣策略 | PR-AUC | ROC-AUC | F1 | Precision | Recall | MCC | TP / FP / FN | 訓練時間 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `Original` | **0.6534** | 0.8099 | 0.8022 | 0.8690 | 0.7449 | 0.8043 | 73 / 11 / 25 | 8.28s |
| `SMOTE` | 0.3591 | 0.9045 | 0.2169 | 0.1248 | 0.8265 | 0.3188 | 81 / 568 / 17 | 17.57s |
| `ADASYN` | 0.2573 | 0.9035 | 0.1304 | 0.0708 | 0.8265 | 0.2386 | 81 / 1063 / 17 | 19.73s |

> **實測小結**：原始資料下 F1=`0.8022`（Precision `0.8690`）；經 SMOTE / ADASYN 後 PR-AUC 反而由 `0.6534` 驟降至 `0.3591` / `0.2573`。  
> **調校建議**：限制 `max_depth` 與提高 `min_samples_leaf` 可抑制過擬合；實務上建議升級為 RandomForest 或 GBDT 集成模型。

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
from sklearn.tree import DecisionTreeClassifier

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

# 4. 訓練與評估 DecisionTree
for samp, (X_tr, y_tr) in datasets.items():
    clf = DecisionTreeClassifier(max_depth=12, random_state=42)
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_test_sc)
    y_score = clf.predict_proba(X_test_sc)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(
        f"[DecisionTree | {samp:8s}] "
        f"PR-AUC={average_precision_score(y_test, y_score):.4f} | "
        f"ROC-AUC={roc_auc_score(y_test, y_score):.4f} | "
        f"F1={f1_score(y_test, y_pred):.4f} | "
        f"P={precision_score(y_test, y_pred):.4f} | "
        f"R={recall_score(y_test, y_pred):.4f} | "
        f"TP={tp} FP={fp} FN={fn}"
    )
```
