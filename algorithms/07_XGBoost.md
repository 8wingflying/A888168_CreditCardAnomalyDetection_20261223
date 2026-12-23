# 07. 極限梯度提升樹（XGBoost Classifier）

- **演算法類別**：梯度提升樹（GBDT）
- **核心原理**：結合二階泰勒展開近似、L1/L2 正則化與 Histogram 加速技術的梯度提升決策樹框架，為表格型資料競賽與工業界主力演算法。
- **主要優點**：速度與精度兼具（原始僅 1.50 秒、SMOTE 僅 2.21 秒）、對三種取樣策略皆極為穩健（PR-AUC 全部維持在 `0.840–0.859`）。
- **主要限制**：預設 1:1 過採樣會使 Precision 由 `0.9286` 降至 `0.5793`（SMOTE）與 `0.5190`（ADASYN）。

---

## 本專案實測表現（creditcard.csv）

| 取樣策略 | PR-AUC | ROC-AUC | F1 | Precision | Recall | MCC | TP / FP / FN | 訓練時間 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `Original` | 0.8443 | 0.9611 | 0.8571 | 0.9286 | 0.7959 | 0.8595 | 78 / 6 / 20 | 1.50s |
| `SMOTE` | **0.8595** | 0.9791 | 0.6914 | 0.5793 | 0.8571 | 0.7041 | 84 / 61 / 14 | 2.21s |
| `ADASYN` | 0.8403 | 0.9773 | 0.6406 | 0.5190 | 0.8367 | 0.6583 | 82 / 76 / 16 | 7.38s |

> **實測小結**：三種取樣下最穩定的演算法，PR-AUC 皆位居前 10（Original `0.8443`、SMOTE `0.8595`、ADASYN `0.8403`），訓練速度極快。  
> **調校建議**：在原始資料上可透過調整 `scale_pos_weight`（如 10～50）與 `max_depth` / `subsample` 取代全比例過採樣。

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
from xgboost import XGBClassifier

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

# 4. 訓練與評估 XGBoost
for samp, (X_tr, y_tr) in datasets.items():
    clf = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method='hist', n_jobs=-1, random_state=42, eval_metric='logloss')
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_test_sc)
    y_score = clf.predict_proba(X_test_sc)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(
        f"[XGBoost | {samp:8s}] "
        f"PR-AUC={average_precision_score(y_test, y_score):.4f} | "
        f"ROC-AUC={roc_auc_score(y_test, y_score):.4f} | "
        f"F1={f1_score(y_test, y_pred):.4f} | "
        f"P={precision_score(y_test, y_pred):.4f} | "
        f"R={recall_score(y_test, y_pred):.4f} | "
        f"TP={tp} FP={fp} FN={fn}"
    )
```
