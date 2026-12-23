# 10 種異常偵測分類演算法精簡說明與程式碼索引

> 本目錄收錄 30 支異常偵測模型實驗中使用的 **10 種演算法**（每種皆含 `Original`、`SMOTE`、`ADASYN` 三種取樣策略之實測結果與獨立可執行程式碼）。

| 編號 | 演算法文件 | 家族類別 | 最佳取樣策略 | 最佳 PR-AUC | F1 | Precision | Recall |
| :---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| 01 | [邏輯迴歸（Logistic Regression）](01_LogisticRegression.md) | 線性機率分類器 | `Original` | **0.7413** | 0.7168 | 0.8267 | 0.6327 |
| 02 | [線性支援向量機（Linear Support Vector Classification）](02_LinearSVC.md) | 線性最大邊界分類器 | `Original` | **0.7492** | 0.6905 | 0.8286 | 0.5918 |
| 03 | [高斯貝氏分類器（Gaussian Naive Bayes）](03_GaussianNB.md) | 生成式機率模型 | `Original` | **0.0680** | 0.1099 | 0.0587 | 0.8469 |
| 04 | [決策樹（Decision Tree Classifier）](04_DecisionTree.md) | 單一樹狀模型 | `Original` | **0.6534** | 0.8022 | 0.8690 | 0.7449 |
| 05 | [隨機森林（Random Forest Classifier）](05_RandomForest.md) | 袋裝樹集成（Bagging） | `Original` | **0.8692** | 0.8619 | 0.9398 | 0.7959 |
| 06 | [極端隨機樹（Extra-Trees Classifier）](06_ExtraTrees.md) | 袋裝樹集成（Bagging） | `Original` | **0.8718** | 0.8852 | 0.9529 | 0.8265 |
| 07 | [極限梯度提升樹（XGBoost Classifier）](07_XGBoost.md) | 梯度提升樹（GBDT） | `SMOTE` | **0.8595** | 0.6914 | 0.5793 | 0.8571 |
| 08 | [輕量級梯度提升機（LightGBM Classifier）](08_LightGBM.md) | 梯度提升樹（GBDT） | `SMOTE` | **0.7731** | 0.7793 | 0.7217 | 0.8469 |
| 09 | [類別提升樹（CatBoost Classifier）](09_CatBoost.md) | 梯度提升樹（GBDT） | `Original` | **0.8783** | 0.8729 | 0.9518 | 0.8061 |
| 10 | [多層感知器神經網路（Multi-Layer Perceptron）](10_MLPClassifier.md) | 深度學習神經網路 | `Original` | **0.8564** | 0.8195 | 0.7850 | 0.8571 |

---

## 執行需求
```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost lightgbm catboost
```
