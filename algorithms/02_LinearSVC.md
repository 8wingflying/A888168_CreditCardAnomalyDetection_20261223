# 02. 線性支援向量機（Linear Support Vector Classification）

- **演算法類別**：線性最大邊界分類器
- **核心原理**：在特徵空間中尋找最大化正負類別間隔（Margin）的超平面，適合高維線性可分資料，較核函數 SVM 更能應付數十萬筆大資料集。
- **主要優點**：對高維特徵（如 PCA 後的 V1–V28）運算高效、不易受少量極端值影響、原始資料 PR-AUC 優於 LogisticRegression。
- **主要限制**：不直接輸出機率（需透過 `decision_function` 計算 AUC）；與邏輯迴歸相同，搭配 SMOTE/ADASYN 易產生大量誤報。

---

## 本專案實測表現（creditcard.csv）

| 取樣策略 | PR-AUC | ROC-AUC | F1 | Precision | Recall | MCC | TP / FP / FN | 訓練時間 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `Original` | **0.7492** | 0.9431 | 0.6905 | 0.8286 | 0.5918 | 0.6998 | 58 / 12 / 40 | 0.51s |
| `SMOTE` | 0.7301 | 0.9750 | 0.1210 | 0.0648 | 0.9082 | 0.2393 | 89 / 1284 / 9 | 1.88s |
| `ADASYN` | 0.7436 | 0.9747 | 0.0369 | 0.0188 | 0.9184 | 0.1249 | 90 / 4692 / 8 | 2.83s |

> **實測小結**：原始資料下 PR-AUC 達 `0.7492`、誤報僅 12 筆；經 ADASYN 後 Recall 達 `0.9184`，但 FP 高達 4,692 筆。  
> **調校建議**：若需要輸出機率以進行閾值調校，可用 `CalibratedClassifierCV(LinearSVC())` 包裝，並搭配調整正規化參數 `C`。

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
from sklearn.svm import LinearSVC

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

# 4. 訓練與評估 LinearSVC
for samp, (X_tr, y_tr) in datasets.items():
    clf = LinearSVC(dual='auto', max_iter=2000, random_state=42)
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_test_sc)
    y_score = clf.decision_function(X_test_sc)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(
        f"[LinearSVC | {samp:8s}] "
        f"PR-AUC={average_precision_score(y_test, y_score):.4f} | "
        f"ROC-AUC={roc_auc_score(y_test, y_score):.4f} | "
        f"F1={f1_score(y_test, y_pred):.4f} | "
        f"P={precision_score(y_test, y_pred):.4f} | "
        f"R={recall_score(y_test, y_pred):.4f} | "
        f"TP={tp} FP={fp} FN={fn}"
    )
```
