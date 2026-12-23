# 05. 隨機森林（Random Forest Classifier）

- **演算法類別**：袋裝樹集成（Bagging）
- **核心原理**：透過自助抽樣（Bootstrap）與隨機特徵子集平行訓練多棵決策樹，並以多數決或平均機率彙整預測結果，大幅降低單棵樹的過擬合風險。
- **主要優點**：準確度高且極度穩健、原生支援多核心平行運算、在原始資料下 PR-AUC 排名全場第 3（`0.8692`），誤報僅 5 筆。
- **主要限制**：在 45 萬筆過採樣資料上訓練時間較長（ADASYN 達 72 秒）、模型體積較大。

---

## 本專案實測表現（creditcard.csv）

| 取樣策略 | PR-AUC | ROC-AUC | F1 | Precision | Recall | MCC | TP / FP / FN | 訓練時間 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `Original` | **0.8692** | 0.9755 | 0.8619 | 0.9398 | 0.7959 | 0.8646 | 78 / 5 / 20 | 12.62s |
| `SMOTE` | 0.8545 | 0.9650 | 0.7558 | 0.6891 | 0.8367 | 0.7589 | 82 / 37 / 16 | 25.27s |
| `ADASYN` | 0.8077 | 0.9735 | 0.5806 | 0.4475 | 0.8265 | 0.6073 | 81 / 100 / 17 | 72.11s |

> **實測小結**：原始資料表現最佳（PR-AUC `0.8692`、F1 `0.8619`、Precision `0.9398`）；SMOTE 下仍維持 `0.8545` PR-AUC。  
> **調校建議**：在原始資料上可增加 `n_estimators=300` 或搭配 `class_weight='balanced_subsample'` 進一步微調召回率。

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
from sklearn.ensemble import RandomForestClassifier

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

# 4. 訓練與評估 RandomForest
for samp, (X_tr, y_tr) in datasets.items():
    clf = RandomForestClassifier(n_estimators=100, max_depth=16, n_jobs=-1, random_state=42)
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_test_sc)
    y_score = clf.predict_proba(X_test_sc)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(
        f"[RandomForest | {samp:8s}] "
        f"PR-AUC={average_precision_score(y_test, y_score):.4f} | "
        f"ROC-AUC={roc_auc_score(y_test, y_score):.4f} | "
        f"F1={f1_score(y_test, y_pred):.4f} | "
        f"P={precision_score(y_test, y_pred):.4f} | "
        f"R={recall_score(y_test, y_pred):.4f} | "
        f"TP={tp} FP={fp} FN={fn}"
    )
```
