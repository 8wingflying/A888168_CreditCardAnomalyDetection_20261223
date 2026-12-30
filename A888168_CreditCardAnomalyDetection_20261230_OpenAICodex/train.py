"""Run the supervised anomaly detection benchmark on the local CSV."""
import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

from imblearn.over_sampling import ADASYN, SMOTE
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from modeling import FEATURES, SEED, make_umap, TSNEProjection

SAMPLERS = {
    "Original": None,
    "SMOTE": SMOTE,
    "ADASYN": ADASYN,
}


def classifiers():
    return {
        "Logistic Regression": LogisticRegression(max_iter=600),
        "LDA": LinearDiscriminantAnalysis(),
        "Gaussian Naive Bayes": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=11, weights="distance", n_jobs=4),
        "Decision Tree": DecisionTreeClassifier(max_depth=9, min_samples_leaf=8, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=4, random_state=SEED),
        "Extra Trees": ExtraTreesClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=4, random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=100, random_state=SEED),
        "AdaBoost": AdaBoostClassifier(n_estimators=60, random_state=SEED),
        "MLP": MLPClassifier(hidden_layer_sizes=(32,), early_stopping=True, max_iter=160, random_state=SEED),
    }


def prevalence(labels):
    return {"rows": int(len(labels)), "fraud": int(labels.sum()), "rate": float(labels.mean())}


def assess(labels, scores, threshold):
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "ap": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def best_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    total = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], total,
                   out=np.zeros_like(total), where=total > 0)
    return float(thresholds[np.argmax(f1)])


def run(csv_path, output):
    output.mkdir(exist_ok=True, parents=True)
    frame = pd.read_csv(csv_path)
    if set(frame) != {*FEATURES, "Class"} or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("CSV must contain the expected fields with finite numeric values.")
    labels = frame["Class"].to_numpy()
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Class must contain 0 and 1.")
    features = frame.loc[:, FEATURES].to_numpy()
    # Keep identical feature vectors in one split, even when their labels differ.
    groups = pd.util.hash_pandas_object(frame.loc[:, FEATURES], index=False).to_numpy()
    _, group_index, membership = np.unique(groups, return_index=True, return_inverse=True)
    group_labels = np.zeros(len(group_index), dtype=int)
    np.maximum.at(group_labels, membership, labels)
    group_train, group_hold = train_test_split(np.arange(len(group_labels)), test_size=.4,
                                               random_state=SEED, stratify=group_labels)
    group_val, group_test = train_test_split(group_hold, test_size=.5,
                                             random_state=SEED, stratify=group_labels[group_hold])
    train, val, test = (np.flatnonzero(np.isin(membership, indices))
                        for indices in (group_train, group_val, group_test))
    rng = np.random.default_rng(SEED)
    negatives = train[labels[train] == 0]
    fit = rng.permutation(np.r_[train[labels[train] == 1],
                                rng.choice(negatives, min(35_000, len(negatives)), replace=False)])
    scaler = StandardScaler().fit(features[fit])
    train_x, val_x, test_x = (scaler.transform(features[rows]) for rows in (fit, val, test))
    train_y, val_y, test_y = labels[fit], labels[val], labels[test]
    stats = {
        "dataset": prevalence(labels), "training": prevalence(labels[train]),
        "fit": prevalence(train_y), "validation": prevalence(val_y), "test": prevalence(test_y),
        "duplicate_feature_rows": int(len(frame) - len(group_labels)),
        "seed": SEED, "features": FEATURES,
    }
    results = []
    candidates = {}
    resampled = {}

    def evaluate(sampler, name, reduction, reducer, matrices):
        start = perf_counter()
        tr, va, te = matrices
        key = reduction, sampler
        if key not in resampled:
            factory = SAMPLERS[sampler]
            resampled[key] = (tr, train_y) if factory is None else factory(
                sampling_strategy=.2, random_state=SEED).fit_resample(tr, train_y)
        sampled_x, sampled_y = resampled[key]
        model = classifiers()[name].fit(sampled_x, sampled_y)
        val_scores = model.predict_proba(va)[:, 1]
        threshold = best_threshold(val_y, val_scores)
        row = {
            "stage": "baseline" if reduction == "None" else "advanced",
            "reduction": reduction, "sampler": sampler, "classifier": name,
            "threshold": threshold, "fit_rows": len(sampled_y), "fit_fraud": int(sampled_y.sum()),
            "validation": assess(val_y, val_scores, threshold),
            "seconds": round(perf_counter() - start, 2),
        }
        results.append(row)
        candidates[reduction, sampler, name] = reducer, model, te
        print(f"{len(results):02d} {reduction:6} {sampler:8} {name:24} AP(val)={row['validation']['ap']:.5f}", flush=True)

    for sampler, name in product(SAMPLERS, classifiers()):
        evaluate(sampler, name, "None", None, (train_x, val_x, test_x))

    def rank(row):
        return row["validation"]["ap"], row["validation"]["f1"]

    top_baseline = sorted(results, key=rank, reverse=True)[:2]
    reducers = {"PCA": PCA(n_components=12, random_state=SEED),
                "t-SNE": TSNEProjection(), "UMAP": make_umap()}
    stats["reduction_seconds"] = {}
    for reduction, reducer in reducers.items():
        start = perf_counter()
        transformed_train = reducer.fit_transform(train_x) if reduction == "PCA" else reducer.fit(train_x, train_y).transform(train_x)
        matrices = transformed_train, reducer.transform(val_x), reducer.transform(test_x)
        stats["reduction_seconds"][reduction] = round(perf_counter() - start, 2)
        for row in top_baseline:
            evaluate(row["sampler"], row["classifier"], reduction, reducer, matrices)

    # Lock selection before scoring the held-out split.
    winner = max(results, key=rank)
    stats["winner"] = {key: winner[key] for key in ("reduction", "sampler", "classifier", "threshold")}
    stats["umap_backend"] = reducers["UMAP"].__class__.__name__
    for row in results:
        reducer, model, test_matrix = candidates[row["reduction"], row["sampler"], row["classifier"]]
        scores = model.predict_proba(test_matrix)[:, 1]
        row["test"] = assess(test_y, scores, row["threshold"])
        if row is winner:
            precision, recall, _ = precision_recall_curve(test_y, scores)
            stats["winner_pr"] = {"precision": precision.tolist(), "recall": recall.tolist()}
            joblib.dump({"features": FEATURES, "scaler": scaler, "reducer": reducer, "model": model,
                         "selection": stats["winner"]}, output / "model.joblib", compress=3)
    pd.json_normalize(results, sep="_").to_csv(output / "leaderboard.csv", index=False)
    (output / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved all {len(results)} results. Winner: {stats['winner']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("creditcard.csv"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    options = parser.parse_args()
    with threadpool_limits(limits=4):
        run(options.csv, options.output)
