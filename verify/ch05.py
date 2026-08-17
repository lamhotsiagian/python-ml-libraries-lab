"""Chapter 5 (scikit-learn) -- executes every listing printed in the chapter."""
import os
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             classification_report, confusion_matrix,
                             roc_auc_score, silhouette_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     RepeatedStratifiedKFold, cross_val_score,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
BRONZE, DEEP, ROSE, TEAL, SAND, INK, GREY = (
    "#9C6239", "#6B3F22", "#9A5A5E", "#4E7C6B", "#C7A890", "#2A1E18", "#6E6259")
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": GREY, "ytick.color": GREY,
                     "grid.color": "#E0D5C9", "legend.frameon": False,
                     "savefig.dpi": 200, "figure.facecolor": "white"})

def sep(t): print("\n===== " + t + " =====")

RANDOM_STATE = 42
penguins = pd.read_csv("data/penguins.csv")
penguins = penguins.dropna(subset=["sex"]).reset_index(drop=True)

NUM = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
CAT = ["species", "island"]
X = penguins[NUM + CAT]
y = (penguins["sex"] == "Male").astype(int)

sep("0. task setup")
print("X shape:", X.shape, "| positive rate:", round(float(y.mean()), 4))
print(X.isna().sum().to_string())

sep("1. train/test split")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE)
print("train:", X_train.shape, "test:", X_test.shape)
print("train positive rate:", round(float(y_train.mean()), 4),
      "| test positive rate:", round(float(y_test.mean()), 4))

sep("2. preprocessing with ColumnTransformer")
numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", drop="first"))])
pre = ColumnTransformer([("num", numeric, NUM), ("cat", categorical, CAT)])
pre.fit(X_train)
print("output width:", pre.transform(X_train).shape[1])
print("feature names:", list(pre.get_feature_names_out()))

sep("3. baseline")
dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print("majority-class accuracy:", round(dummy.score(X_test, y_test), 4))

sep("4. model comparison with repeated stratified CV")
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=RANDOM_STATE)
models = {
    "LogisticRegression": LogisticRegression(max_iter=5000, C=1.0),
    "KNeighbors(k=15)": KNeighborsClassifier(n_neighbors=15),
    "DecisionTree(d=4)": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
    "RandomForest(300)": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
    "SVC(rbf)": SVC(kernel="rbf", C=1.0, probability=True, random_state=RANDOM_STATE),
}
scores = {}
for name, est in models.items():
    pipe = Pipeline([("pre", pre), ("model", est)])
    s = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
    scores[name] = s
    print(f"{name:<20} roc_auc = {s.mean():.4f} +/- {s.std():.4f}")

fig, ax = plt.subplots(figsize=(5.6, 2.8), constrained_layout=True)
bp = ax.boxplot([scores[k] for k in models], tick_labels=list(models),
                patch_artist=True, widths=0.55, vert=True)
for patch in bp["boxes"]:
    patch.set_facecolor(BRONZE); patch.set_alpha(0.5); patch.set_edgecolor(DEEP)
for m in bp["medians"]: m.set_color(DEEP)
ax.set_ylabel("ROC AUC (20 folds)"); ax.grid(True, axis="y", alpha=0.6)
ax.tick_params(axis="x", labelrotation=18, labelsize=7)
ax.set_title("Model comparison, 5-fold x 4 repeats")
fig.savefig(f"{OUT}/ch05_model_comparison.pdf", bbox_inches="tight")
plt.close(fig)

sep("5. DATA LEAKAGE demonstration")
# WRONG: scale on all data before splitting.
scaler_all = StandardScaler().fit(pd.get_dummies(X)[NUM].fillna(X[NUM].median()))
# Use a synthetic high-dimensional example where leakage is unmistakable.
rng = np.random.default_rng(0)
n, p = 120, 4000
Xn = rng.standard_normal((n, p))
yn = rng.integers(0, 2, n)
from sklearn.feature_selection import SelectKBest, f_classif
# WRONG: select features using ALL the labels, then cross-validate.
sel = SelectKBest(f_classif, k=20).fit(Xn, yn)
leaky = cross_val_score(LogisticRegression(max_iter=2000), sel.transform(Xn), yn, cv=5)
# RIGHT: selection inside the pipeline, refitted on every training fold.
honest_pipe = Pipeline([("select", SelectKBest(f_classif, k=20)),
                        ("model", LogisticRegression(max_iter=2000))])
honest = cross_val_score(honest_pipe, Xn, yn, cv=5)
print(f"pure noise, 120 samples x 4000 features (true accuracy = 0.50)")
print(f"  selection BEFORE cv (leaky) : {leaky.mean():.4f}")
print(f"  selection INSIDE pipeline   : {honest.mean():.4f}")

sep("6. hyperparameter tuning: GridSearchCV")
grid_pipe = Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=5000))])
grid = GridSearchCV(
    grid_pipe,
    param_grid={"model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "pre__num__impute__strategy": ["median", "mean"]},
    scoring="roc_auc", cv=5, n_jobs=1, refit=True)
grid.fit(X_train, y_train)
print("best params :", grid.best_params_)
print("best cv auc :", round(grid.best_score_, 4))
cvres = pd.DataFrame(grid.cv_results_)[
    ["param_model__C", "param_pre__num__impute__strategy",
     "mean_test_score", "std_test_score"]].sort_values("mean_test_score", ascending=False)
print(cvres.head(5).round(4).to_string(index=False))

sep("7. RandomizedSearchCV on a random forest")
rf_pipe = Pipeline([("pre", pre), ("model", RandomForestClassifier(random_state=RANDOM_STATE))])
rand = RandomizedSearchCV(
    rf_pipe,
    param_distributions={
        "model__n_estimators": [100, 200, 400, 800],
        "model__max_depth": [None, 3, 5, 8, 12],
        "model__min_samples_leaf": [1, 2, 4, 8],
        "model__max_features": ["sqrt", "log2", None],
    },
    n_iter=25, scoring="roc_auc", cv=5, random_state=RANDOM_STATE, n_jobs=1)
rand.fit(X_train, y_train)
print("best params :", rand.best_params_)
print("best cv auc :", round(rand.best_score_, 4))

sep("8. final evaluation on the held-out test set")
best = grid.best_estimator_
proba = best.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)
print(classification_report(y_test, pred, target_names=["Female", "Male"], digits=3))
print("confusion matrix:\n", confusion_matrix(y_test, pred))
print("test roc auc:", round(roc_auc_score(y_test, proba), 4))

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), constrained_layout=True)
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=["Female", "Male"], cmap="copper_r",
    colorbar=False, ax=axes[0])
axes[0].set_title("Confusion matrix (threshold 0.5)")
axes[0].grid(False)
RocCurveDisplay.from_predictions(y_test, proba, ax=axes[1],
                                 name="tuned logistic regression",
                                 curve_kwargs=dict(color=BRONZE, lw=1.8))
axes[1].plot([0, 1], [0, 1], ls="--", lw=1.0, color=GREY)
axes[1].set_title("ROC curve, held-out test set")
axes[1].grid(True, alpha=0.6)
fig.savefig(f"{OUT}/ch05_eval.pdf", bbox_inches="tight")
plt.close(fig)

sep("9. threshold matters")
for thr in (0.3, 0.5, 0.7):
    p = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, p).ravel()
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn)
    print(f"threshold={thr:.1f}  precision={prec:.3f}  recall={rec:.3f}  "
          f"fp={fp}  fn={fn}")

sep("10. permutation importance")
r = permutation_importance(best, X_test, y_test, n_repeats=30,
                           random_state=RANDOM_STATE, scoring="roc_auc")
imp = pd.DataFrame({"feature": X_test.columns,
                    "importance": r.importances_mean,
                    "std": r.importances_std}).sort_values("importance", ascending=False)
print(imp.round(4).to_string(index=False))

sep("11. unsupervised: PCA + KMeans on the numeric features")
num_only = Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler())])
Z = num_only.fit_transform(penguins[NUM])
pca = PCA(n_components=4, random_state=RANDOM_STATE).fit(Z)
print("explained variance ratio:", pca.explained_variance_ratio_.round(4))
print("cumulative              :", pca.explained_variance_ratio_.cumsum().round(4))
P = pca.transform(Z)[:, :2]

for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z)
    print(f"k={k}  inertia={km.inertia_:9.2f}  silhouette={silhouette_score(Z, km.labels_):.4f}")

km3 = KMeans(n_clusters=3, n_init=10, random_state=RANDOM_STATE).fit(Z)
ct = pd.crosstab(penguins["species"], km3.labels_)
print("\nspecies vs cluster:\n", ct.to_string())

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), constrained_layout=True)
for sp, colour in zip(sorted(penguins["species"].unique()), (BRONZE, TEAL, ROSE)):
    m = (penguins["species"] == sp).to_numpy()
    axes[0].scatter(P[m, 0], P[m, 1], s=12, alpha=0.75, color=colour, label=sp)
axes[0].set_title("PCA, coloured by true species")
axes[0].legend(fontsize=7); axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")
for c, colour in zip(range(3), (DEEP, SAND, TEAL)):
    m = km3.labels_ == c
    axes[1].scatter(P[m, 0], P[m, 1], s=12, alpha=0.75, color=colour, label=f"cluster {c}")
axes[1].scatter(*pca.transform(km3.cluster_centers_)[:, :2].T, marker="X", s=90,
                color=ROSE, edgecolor="white", linewidth=1.0, label="centroids", zorder=5)
axes[1].set_title("KMeans (k=3) in the same space")
axes[1].legend(fontsize=7); axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2")
for ax in axes: ax.grid(True, alpha=0.6)
fig.savefig(f"{OUT}/ch05_unsupervised.pdf", bbox_inches="tight")
plt.close(fig)

sep("12. cross_validate with multiple metrics")
res = cross_validate(best, X_train, y_train, cv=5,
                     scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
                     return_train_score=True)
summary = pd.DataFrame({k: v for k, v in res.items() if k.startswith(("test", "train"))})
print(summary.mean().round(4).to_string())

print("\nfigures:", sorted(f for f in os.listdir(OUT) if f.startswith("ch05")))
import sklearn
print("sklearn version:", sklearn.__version__)
