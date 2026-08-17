"""Insert \\index{} markers at the first occurrence of each key term.

The back-of-book index is built by makeindex from \\index commands scattered
through the source. Rather than sprinkle them by hand (and forget half), this
script inserts one marker at the first place each term is actually defined or
demonstrated. It is idempotent: a term that already has a marker is skipped.

Run from the ebook directory:

    python3 tools/add_index_entries.py
"""

from __future__ import annotations

import pathlib
import re

# chapter file -> [(anchor text to find, index entry to insert after it)]
TERMS: dict[str, list[tuple[str, str]]] = {
    "chapter_01.tex": [
        (r"\subsection{What an array really is}", "strides"),
        (r"\subsection{Data types and the silent failures they cause}", "dtype"),
        (r"\subsection{Indexing, slicing, views, and copies}", "view (NumPy)"),
        (r"\subsection{Indexing, slicing, views, and copies}", "copy (NumPy)"),
        (r"\subsection{Reshaping, transposing, and contiguity}", "reshaping"),
        (r"\subsection{Broadcasting}", "broadcasting"),
        (r"\subsection{Vectorisation, and how much it is actually worth}", "vectorization"),
        (r"\subsection{Aggregations and the axis argument}", "aggregation"),
        (r"\subsection{Matrix products}", "matrix multiplication"),
        (r"\subsection{Numerical stability: why \texttt{inv} is almost always wrong}",
         "numerical stability"),
        (r"\subsection{Numerical stability: why \texttt{inv} is almost always wrong}",
         "condition number"),
        (r"\subsection{Random numbers you can defend in review}", "random number generation"),
        (r"\subsection{Random numbers you can defend in review}", "reproducibility"),
        (r"\subsection{Problem statement}", "ridge regression"),
    ],
    "chapter_02.tex": [
        (r"\subsection{Series, DataFrame, and the index}", "index (Pandas)"),
        (r"\subsection{Loading data with a schema, not a guess}", "data loading"),
        (r"\subsection{Duplicates}", "duplicate records"),
        (r"\subsection{Inconsistent categories}", "categorical dtype"),
        (r"\subsection{Missing values}", "missing values"),
        (r"\subsection{Missing values}", "imputation"),
        (r"\subsection{Outliers}", "outlier detection"),
        (r"\subsection{GroupBy: split, apply, combine}", "GroupBy"),
        (r"\subsection{\texttt{transform}: group statistics as features}",
         "feature engineering"),
        (r"\subsection{Merge, join, and concatenate}", "merge"),
        (r"\subsection{Merge, join, and concatenate}", "join"),
        (r"\subsection{Pivot tables}", "pivot table"),
        (r"\section{Practical Lab: A Cleaning and Feature Engineering Pipeline}",
         "data quality validation"),
    ],
    "chapter_03.tex": [
        (r"\subsection{Figure, Axes, and the two interfaces}", "figure (Matplotlib)"),
        (r"\subsection{Figure, Axes, and the two interfaces}", "axes"),
        (r"\subsection{A style you can reuse}", "rcParams"),
        (r"\section{Essential Charts}", "histogram"),
        (r"\section{Essential Charts}", "scatter plot"),
        (r"\section{Essential Charts}", "box plot"),
        (r"\section{Essential Charts}", "bar chart"),
        (r"\subsection{Annotation}", "annotation"),
        (r"\subsection{The axis that lies}", "visualization ethics"),
        (r"\subsection{Reading the curve}", "learning curve"),
        (r"\subsection{Reading the curve}", "overfitting"),
    ],
    "chapter_04.tex": [
        (r"\subsection{Long-form data and the semantic mapping}", "tidy data"),
        (r"\subsection{Figure-level and axes-level functions}", "FacetGrid"),
        (r"\section{Distribution Analysis}", "kernel density estimate"),
        (r"\section{Distribution Analysis}", "violin plot"),
        (r"\subsection{Simpson's paradox on real data}", "Simpson's paradox"),
        (r"\subsection{Simpson's paradox on real data}", "correlation"),
        (r"\subsection{Joint and pair plots}", "pair plot"),
        (r"\section{Categorical Analysis}", "count plot"),
        (r"\section{Correlation Heatmaps and Faceting}", "heatmap"),
        (r"\subsection{The EDA protocol}", "exploratory data analysis"),
    ],
    "chapter_05.tex": [
        (r"\subsection{Features, labels, and the split}", "train-test split"),
        (r"\subsection{Features, labels, and the split}", "stratification"),
        (r"\section{Preprocessing and the \texttt{ColumnTransformer}}", "ColumnTransformer"),
        (r"\section{Preprocessing and the \texttt{ColumnTransformer}}", "one-hot encoding"),
        (r"\section{Preprocessing and the \texttt{ColumnTransformer}}", "standardization"),
        (r"\section{Data Leakage, Measured}", "feature selection"),
        (r"\subsection{Comparing candidates properly}", "logistic regression"),
        (r"\subsection{Comparing candidates properly}", "random forest"),
        (r"\subsection{Comparing candidates properly}", "support vector machine"),
        (r"\subsection{Comparing candidates properly}", "K-nearest neighbors"),
        (r"\subsection{Comparing candidates properly}", "decision tree"),
        (r"\subsection{Hyperparameter tuning}", "hyperparameter tuning"),
        (r"\subsection{Hyperparameter tuning}", "GridSearchCV"),
        (r"\subsection{Hyperparameter tuning}", "RandomizedSearchCV"),
        (r"\section{Model Evaluation}", "confusion matrix"),
        (r"\section{Model Evaluation}", "ROC AUC"),
        (r"\section{Model Evaluation}", "precision"),
        (r"\section{Model Evaluation}", "recall"),
        (r"\subsection{Permutation importance}", "permutation importance"),
        (r"\section{Unsupervised Learning}", "K-Means"),
        (r"\section{Unsupervised Learning}", "principal component analysis"),
        (r"\section{Unsupervised Learning}", "silhouette score"),
    ],
    "chapter_06.tex": [
        (r"\subsection{Scientific constants}", "scientific constants"),
        (r"\subsection{Unconstrained minimisation}", "objective function"),
        (r"\subsection{Unconstrained minimisation}", "gradient"),
        (r"\subsection{Constrained optimisation}", "constraints"),
        (r"\subsection{Curve fitting and root finding}", "curve fitting"),
        (r"\section{Numerical Integration and Interpolation}", "numerical integration"),
        (r"\section{Numerical Integration and Interpolation}", "interpolation"),
        (r"\section{Signal Processing}", "signal processing"),
        (r"\subsection{Distributions as objects}", "probability distributions"),
        (r"\subsection{Hypothesis testing, done properly}", "hypothesis testing"),
        (r"\subsection{Hypothesis testing, done properly}", "statistical significance"),
        (r"\subsection{Hypothesis testing, done properly}", "effect size"),
        (r"\subsection{Drift detection}", "drift detection"),
        (r"\subsection{Drift detection}", "Kolmogorov-Smirnov test"),
        (r"\subsection{Multiple comparisons}", "multiple comparisons"),
        (r"\section{Advanced Linear Algebra}", "matrix decomposition"),
        (r"\section{Advanced Linear Algebra}", "eigenvalues"),
        (r"\section{Advanced Linear Algebra}", "eigenvectors"),
        (r"\section{Advanced Linear Algebra}", "singular value decomposition"),
        (r"\section{Practical Lab: An A/B Test with Power Analysis}", "A/B testing"),
        (r"\section{Practical Lab: An A/B Test with Power Analysis}", "statistical power"),
    ],
}


def main() -> None:
    for filename, entries in TERMS.items():
        path = pathlib.Path(filename)
        if not path.exists():
            print(f"skip {filename}: not found")
            continue
        text = path.read_text(encoding="utf-8")
        added = 0
        for anchor, term in entries:
            marker = "\\index{" + term + "}"
            if marker in text:
                continue
            position = text.find(anchor)
            if position < 0:
                print(f"  ! anchor not found in {filename}: {anchor[:50]}")
                continue
            insert_at = position + len(anchor)
            text = text[:insert_at] + marker + text[insert_at:]
            added += 1
        path.write_text(text, encoding="utf-8")
        print(f"{filename}: added {added} index markers")


if __name__ == "__main__":
    main()
