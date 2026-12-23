# 06. 極端隨機樹（Extra-Trees Classifier）

- **演算法類別**：袋裝樹集成（Bagging）
- **核心原理**：與隨機森林類似，但在每個節點進一步「隨機抽取切分門檻」而非尋找最佳切分點，同時提升訓練速度並進一步降低模型方差。
- **主要優點**：全場最高 F1（`0.8852`）與最高 Precision（`0.9529`）、訓練速度較 RandomForest 快 3 倍（原始僅 4.26 秒）、SMOTE 版創下全場最高 ROC-AUC（`0.9869`）。
- **主要限制**：搭配 ADASYN 時誤報顯著增加（FP=423），使 F1 掉至 `0.2862`。

---

## 本專案實測表現（creditcard.csv）

| 取樣策略 | PR-AUC | ROC-AUC | F1 | Precision | Recall | MCC | TP / FP / FN | 訓練時間 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `Original` | **0.8718** | 0.9763 | 0.8852 | 0.9529 | 0.8265 | 0.8873 | 81 / 4 / 17 | 4.26s |
| `SMOTE` | 0.8603 | 0.9869 | 0.7257 | 0.6187 | 0.8776 | 0.7363 | 86 / 53 / 12 | 18.01s |
| `ADASYN` | 0.8277 | 0.9767 | 0.2862 | 0.1706 | 0.8878 | 0.3873 | 87 / 423 / 11 | 21.27s |

> **實測小結**：原始資料以 `F1=0.8852`、`PR-AUC=0.8718`（TP=81, FP=4）奪得 F1 冠軍；SMOTE 版則以 `ROC-AUC=0.9869` 拿下全場最高 ROC。  
> **調校建議**：本實驗綜合表現最亮眼模型之一，建議直接使用 `Original` 版本並透過閾值調校控管誤報與召回平衡。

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
from sklearn.ensemble import ExtraTreesClassifier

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

# 4. 訓練與評估 ExtraTrees
for samp, (X_tr, y_tr) in datasets.items():
    clf = ExtraTreesClassifier(n_estimators=100, max_depth=16, n_jobs=-1, random_state=42)
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_test_sc)
    y_score = clf.predict_proba(X_test_sc)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(
        f"[ExtraTrees | {samp:8s}] "
        f"PR-AUC={average_precision_score(y_test, y_score):.4f} | "
        f"ROC-AUC={roc_auc_score(y_test, y_score):.4f} | "
        f"F1={f1_score(y_test, y_pred):.4f} | "
        f"P={precision_score(y_test, y_pred):.4f} | "
        f"R={recall_score(y_test, y_pred):.4f} | "
        f"TP={tp} FP={fp} FN={fn}"
    )
```
