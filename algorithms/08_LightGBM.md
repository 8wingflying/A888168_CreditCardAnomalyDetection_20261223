# 08. 輕量級梯度提升機（LightGBM Classifier）

- **演算法類別**：梯度提升樹（GBDT）
- **核心原理**：微軟開發的高速梯度提升框架，採用 Leaf-wise（按葉子最大增益）生長策略與直方圖演算法，記憶體占用低且速度極快。
- **主要優點**：訓練速度極快（1.1～4.9 秒）；經 SMOTE 平衡後表現大幅躍升，F1 達 `0.7793`（所有 SMOTE 模型最高！）。
- **主要限制**：在極端不平衡原始資料下若使用預設學習率與未限深度，Leaf-wise 容易過擬合發散，導致 PR-AUC 僅 `0.1744`。

---

## 本專案實測表現（creditcard.csv）

| 取樣策略 | PR-AUC | ROC-AUC | F1 | Precision | Recall | MCC | TP / FP / FN | 訓練時間 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `Original` | 0.1744 | 0.7539 | 0.4082 | 0.3401 | 0.5102 | 0.4154 | 50 / 97 / 48 | 1.13s |
| `SMOTE` | **0.7731** | 0.9482 | 0.7793 | 0.7217 | 0.8469 | 0.7814 | 83 / 32 / 15 | 1.84s |
| `ADASYN` | 0.2662 | 0.9373 | 0.4403 | 0.2975 | 0.8469 | 0.5007 | 83 / 196 / 15 | 4.88s |

> **實測小結**：本實驗受 SMOTE 改善幅度最大的模型：PR-AUC 由 `0.1744 → 0.7731`（+0.5987）、F1 由 `0.4082 → 0.7793`。  
> **調校建議**：若於原始資料訓練 LightGBM，務必降低 `learning_rate`（如 `0.03`）、設定 `max_depth=6`、`min_child_samples=50` 或啟用 `early_stopping`。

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
from lightgbm import LGBMClassifier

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

# 4. 訓練與評估 LightGBM
for samp, (X_tr, y_tr) in datasets.items():
    clf = LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, n_jobs=-1, random_state=42, verbose=-1)
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_test_sc)
    y_score = clf.predict_proba(X_test_sc)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(
        f"[LightGBM | {samp:8s}] "
        f"PR-AUC={average_precision_score(y_test, y_score):.4f} | "
        f"ROC-AUC={roc_auc_score(y_test, y_score):.4f} | "
        f"F1={f1_score(y_test, y_pred):.4f} | "
        f"P={precision_score(y_test, y_pred):.4f} | "
        f"R={recall_score(y_test, y_pred):.4f} | "
        f"TP={tp} FP={fp} FN={fn}"
    )
```
