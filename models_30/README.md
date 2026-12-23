# 30 支異常偵測獨立模型說明與程式碼總索引

> 本目錄將 **10 種分類演算法 × 3 種取樣策略（Original / SMOTE / ADASYN）** 完整拆分為 **30 份獨立說明檔（`.md`）與 30 支獨立可執行腳本（`.py`）**，共 60 個模型檔案。

| 編號 | 取樣策略 | 演算法 | PR-AUC 排名 | PR-AUC | F1 | Precision | Recall | TP/FP/FN | 檔案連結 |
| :---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: | :--- |
| #01 | `Original` | `LogisticRegression` | 第 19 名 | **0.7413** | 0.7168 | 0.8267 | 0.6327 | 62/13/36 | [說明](01_Original_LogisticRegression.md) ｜ [程式](01_Original_LogisticRegression.py) |
| #02 | `Original` | `LinearSVC` | 第 17 名 | **0.7492** | 0.6905 | 0.8286 | 0.5918 | 58/12/40 | [說明](02_Original_LinearSVC.md) ｜ [程式](02_Original_LinearSVC.py) |
| #03 | `Original` | `GaussianNB` | 第 28 名 | **0.0680** | 0.1099 | 0.0587 | 0.8469 | 83/1330/15 | [說明](03_Original_GaussianNB.md) ｜ [程式](03_Original_GaussianNB.py) |
| #04 | `Original` | `DecisionTree` | 第 23 名 | **0.6534** | 0.8022 | 0.8690 | 0.7449 | 73/11/25 | [說明](04_Original_DecisionTree.md) ｜ [程式](04_Original_DecisionTree.py) |
| #05 | `Original` | `RandomForest` | 第 3 名 | **0.8692** | 0.8619 | 0.9398 | 0.7959 | 78/5/20 | [說明](05_Original_RandomForest.md) ｜ [程式](05_Original_RandomForest.py) |
| #06 | `Original` | `ExtraTrees` | 第 2 名 | **0.8718** | 0.8852 | 0.9529 | 0.8265 | 81/4/17 | [說明](06_Original_ExtraTrees.md) ｜ [程式](06_Original_ExtraTrees.py) |
| #07 | `Original` | `XGBoost` | 第 9 名 | **0.8443** | 0.8571 | 0.9286 | 0.7959 | 78/6/20 | [說明](07_Original_XGBoost.md) ｜ [程式](07_Original_XGBoost.py) |
| #08 | `Original` | `LightGBM` | 第 27 名 | **0.1744** | 0.4082 | 0.3401 | 0.5102 | 50/97/48 | [說明](08_Original_LightGBM.md) ｜ [程式](08_Original_LightGBM.py) |
| #09 | `Original` | `CatBoost` | 第 1 名 | **0.8783** | 0.8729 | 0.9518 | 0.8061 | 79/4/19 | [說明](09_Original_CatBoost.md) ｜ [程式](09_Original_CatBoost.py) |
| #10 | `Original` | `MLPClassifier` | 第 6 名 | **0.8564** | 0.8195 | 0.7850 | 0.8571 | 84/23/14 | [說明](10_Original_MLPClassifier.md) ｜ [程式](10_Original_MLPClassifier.py) |
| #11 | `SMOTE` | `LogisticRegression` | 第 21 名 | **0.7297** | 0.1087 | 0.0578 | 0.9184 | 90/1468/8 | [說明](11_SMOTE_LogisticRegression.md) ｜ [程式](11_SMOTE_LogisticRegression.py) |
| #12 | `SMOTE` | `LinearSVC` | 第 20 名 | **0.7301** | 0.1210 | 0.0648 | 0.9082 | 89/1284/9 | [說明](12_SMOTE_LinearSVC.md) ｜ [程式](12_SMOTE_LinearSVC.py) |
| #13 | `SMOTE` | `GaussianNB` | 第 29 名 | **0.0651** | 0.1055 | 0.0561 | 0.8776 | 86/1446/12 | [說明](13_SMOTE_GaussianNB.md) ｜ [程式](13_SMOTE_GaussianNB.py) |
| #14 | `SMOTE` | `DecisionTree` | 第 24 名 | **0.3591** | 0.2169 | 0.1248 | 0.8265 | 81/568/17 | [說明](14_SMOTE_DecisionTree.md) ｜ [程式](14_SMOTE_DecisionTree.py) |
| #15 | `SMOTE` | `RandomForest` | 第 7 名 | **0.8545** | 0.7558 | 0.6891 | 0.8367 | 82/37/16 | [說明](15_SMOTE_RandomForest.md) ｜ [程式](15_SMOTE_RandomForest.py) |
| #16 | `SMOTE` | `ExtraTrees` | 第 4 名 | **0.8603** | 0.7257 | 0.6187 | 0.8776 | 86/53/12 | [說明](16_SMOTE_ExtraTrees.md) ｜ [程式](16_SMOTE_ExtraTrees.py) |
| #17 | `SMOTE` | `XGBoost` | 第 5 名 | **0.8595** | 0.6914 | 0.5793 | 0.8571 | 84/61/14 | [說明](17_SMOTE_XGBoost.md) ｜ [程式](17_SMOTE_XGBoost.py) |
| #18 | `SMOTE` | `LightGBM` | 第 16 名 | **0.7731** | 0.7793 | 0.7217 | 0.8469 | 83/32/15 | [說明](18_SMOTE_LightGBM.md) ｜ [程式](18_SMOTE_LightGBM.py) |
| #19 | `SMOTE` | `CatBoost` | 第 8 名 | **0.8534** | 0.6827 | 0.5629 | 0.8673 | 85/66/13 | [說明](19_SMOTE_CatBoost.md) ｜ [程式](19_SMOTE_CatBoost.py) |
| #20 | `SMOTE` | `MLPClassifier` | 第 14 名 | **0.7841** | 0.7562 | 0.7379 | 0.7755 | 76/27/22 | [說明](20_SMOTE_MLPClassifier.md) ｜ [程式](20_SMOTE_MLPClassifier.py) |
| #21 | `ADASYN` | `LogisticRegression` | 第 22 名 | **0.6677** | 0.0366 | 0.0187 | 0.9184 | 90/4731/8 | [說明](21_ADASYN_LogisticRegression.md) ｜ [程式](21_ADASYN_LogisticRegression.py) |
| #22 | `ADASYN` | `LinearSVC` | 第 18 名 | **0.7436** | 0.0369 | 0.0188 | 0.9184 | 90/4692/8 | [說明](22_ADASYN_LinearSVC.md) ｜ [程式](22_ADASYN_LinearSVC.py) |
| #23 | `ADASYN` | `GaussianNB` | 第 30 名 | **0.0587** | 0.0678 | 0.0353 | 0.8878 | 87/2380/11 | [說明](23_ADASYN_GaussianNB.md) ｜ [程式](23_ADASYN_GaussianNB.py) |
| #24 | `ADASYN` | `DecisionTree` | 第 26 名 | **0.2573** | 0.1304 | 0.0708 | 0.8265 | 81/1063/17 | [說明](24_ADASYN_DecisionTree.md) ｜ [程式](24_ADASYN_DecisionTree.py) |
| #25 | `ADASYN` | `RandomForest` | 第 13 名 | **0.8077** | 0.5806 | 0.4475 | 0.8265 | 81/100/17 | [說明](25_ADASYN_RandomForest.md) ｜ [程式](25_ADASYN_RandomForest.py) |
| #26 | `ADASYN` | `ExtraTrees` | 第 12 名 | **0.8277** | 0.2862 | 0.1706 | 0.8878 | 87/423/11 | [說明](26_ADASYN_ExtraTrees.md) ｜ [程式](26_ADASYN_ExtraTrees.py) |
| #27 | `ADASYN` | `XGBoost` | 第 10 名 | **0.8403** | 0.6406 | 0.5190 | 0.8367 | 82/76/16 | [說明](27_ADASYN_XGBoost.md) ｜ [程式](27_ADASYN_XGBoost.py) |
| #28 | `ADASYN` | `LightGBM` | 第 25 名 | **0.2662** | 0.4403 | 0.2975 | 0.8469 | 83/196/15 | [說明](28_ADASYN_LightGBM.md) ｜ [程式](28_ADASYN_LightGBM.py) |
| #29 | `ADASYN` | `CatBoost` | 第 11 名 | **0.8335** | 0.6171 | 0.4854 | 0.8469 | 83/88/15 | [說明](29_ADASYN_CatBoost.md) ｜ [程式](29_ADASYN_CatBoost.py) |
| #30 | `ADASYN` | `MLPClassifier` | 第 15 名 | **0.7772** | 0.6581 | 0.5662 | 0.7857 | 77/59/21 | [說明](30_ADASYN_MLPClassifier.md) ｜ [程式](30_ADASYN_MLPClassifier.py) |

---

## 快速執行範例
```bash
cd D:\A888168_AGY\models_30
python 09_Original_CatBoost.py
python 16_SMOTE_ExtraTrees.py
python 27_ADASYN_XGBoost.py
```
