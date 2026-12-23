# 10. 多層感知器神經網路（Multi-Layer Perceptron）

- **演算法類別**：深度學習神經網路
- **核心原理**：由輸入層、多層全連接隱藏層（本實驗採 `64 → 32` 神經元與 ReLU 激活函數）及輸出層組成的前饋神經網路，透過反向傳播學習複雜非線性邊界。
- **主要優點**：無須樹結構即可達到頂尖水準（原始資料 PR-AUC `0.8564`、ROC-AUC `0.9831`、Recall `0.8571`），且在 SMOTE/ADASYN 下仍保有相對較高的 Precision。
- **主要限制**：對特徵縮放高度敏感（必須標準化）、可解釋性低、在過採樣資料上訓練耗時較久（18–25 秒）。

---

## 本專案實測表現（creditcard.csv）

| 取樣策略 | PR-AUC | ROC-AUC | F1 | Precision | Recall | MCC | TP / FP / FN | 訓練時間 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `Original` | **0.8564** | 0.9831 | 0.8195 | 0.7850 | 0.8571 | 0.8200 | 84 / 23 / 14 | 4.76s |
| `SMOTE` | 0.7841 | 0.9574 | 0.7562 | 0.7379 | 0.7755 | 0.7560 | 76 / 27 / 22 | 25.36s |
| `ADASYN` | 0.7772 | 0.9613 | 0.6581 | 0.5662 | 0.7857 | 0.6663 | 77 / 59 / 21 | 18.11s |

> **實測小結**：原始資料排名全場第 6（PR-AUC `0.8564`、Recall `0.8571`），是原始資料組中 Recall 最高的模型。  
> **調校建議**：非常適合與樹模型（CatBoost / ExtraTrees）組成異質模型融合（Ensemble / Stacking），進一步提升偵測穩健度。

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
from sklearn.neural_network import MLPClassifier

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

# 4. 訓練與評估 MLPClassifier
for samp, (X_tr, y_tr) in datasets.items():
    clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=30, early_stopping=True, batch_size=512, random_state=42)
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_test_sc)
    y_score = clf.predict_proba(X_test_sc)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(
        f"[MLPClassifier | {samp:8s}] "
        f"PR-AUC={average_precision_score(y_test, y_score):.4f} | "
        f"ROC-AUC={roc_auc_score(y_test, y_score):.4f} | "
        f"F1={f1_score(y_test, y_pred):.4f} | "
        f"P={precision_score(y_test, y_pred):.4f} | "
        f"R={recall_score(y_test, y_pred):.4f} | "
        f"TP={tp} FP={fp} FN={fn}"
    )
```
