# Python Machine Learning Libraries Laboratory (python-ml-libraries-lab)

> **Production-grade laboratory, architectural patterns, and property-based test suites for the core Python Machine Learning stack: NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, and SciPy.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Tests Passing](https://img.shields.io/badge/tests-43%20passed-brightgreen.svg)](#running-the-test-suite)
[![Code Style](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Architecture](https://img.shields.io/badge/architecture-leak--free%20pipeline-teal.svg)](#core-engineering-principles)

---

## Executive Overview

This repository is the official production code laboratory and implementation companion for **Python for Machine Learning: The Core Libraries Cheat Sheet**. It contains modular, executable, and rigorously tested implementations of foundational data science and classical machine learning workflows.

In production machine learning systems, subtle defects often bypass standard syntax checkers: silent type coercion, memory leaks from non-contiguous buffers, fan-out joins that artificially inflate metrics, data leakage inside feature scalers, ill-conditioned matrix inversions, and naive p-value rituals without effect size validation.

This repository provides robust, reference-grade implementations designed to demonstrate how senior AI and ML engineers write production code, structure pipelines, enforce data contracts, and prevent common operational failure modes.

---

## Machine Learning Progression Flow

The laboratory follows an end-to-end data and modeling progression where each library serves a distinct, mathematically grounded role:

```text
               +-------------------------------------------+
               |                 Raw Data                  |
               |          (CSV, Parquet, Streams)          |
               +-------------------------------------------+
                                     |
                                     v
               +-------------------------------------------+
               |             1. PANDAS ENGINE              |
               | - Schema validation & declared dtypes     |
               | - Missingness imputation with signal flags|
               | - Join fan-out prevention & contract tests|
               +-------------------------------------------+
                                     |
                                     v
               +-------------------------------------------+
               |              2. NUMPY ENGINE              |
               | - SIMD/BLAS vectorized computations       |
               | - Memory layout (C/Fortran contiguity)    |
               | - Numerically stable linear system solves |
               +-------------------------------------------+
                                     |
                                     v
               +-------------------------------------------+
               |       3. MATPLOTLIB & 4. SEABORN          |
               | - Statistical distribution audits         |
               | - Simpson's paradox automated detection   |
               | - Composable, headless artist figures     |
               +-------------------------------------------+
                                     |
                                     v
               +-------------------------------------------+
               |          5. SCIKIT-LEARN PIPELINE         |
               | - Composite ColumnTransformer pipelines   |
               | - Zero data leakage in nested CV folds    |
               | - Robust inference for unseen categories  |
               | - Single-artifact serialization (joblib)  |
               +-------------------------------------------+
                                     |
                                     v
               +-------------------------------------------+
               |               6. SCIPY ENGINE             |
               | - Frequentist hypothesis & Welch t-tests  |
               | - Statistical power & sample size sizing  |
               | - Kolmogorov-Smirnov data drift detection |
               | - Constrained optimization & SPD solvers  |
               +-------------------------------------------+
```

---

## Core Engineering Principles

Every module in this repository is built against five senior engineering invariants:

1. **Zero Data Leakage by Design**: All transformations, statistical aggregations, imputations, and encodings must learn parameters exclusively on training folds. No scaler, imputer, or selector is ever fitted prior to cross-validation splits.
2. **Numerical Stability over Convenience**: Avoid explicit matrix inversion (`np.linalg.inv`) on real-world matrices. Use dedicated decomposition solvers (`np.linalg.solve`, `scipy.linalg.cho_solve`) that exploit matrix structure (e.g., symmetric positive definite Gram matrices) and prevent catastrophic precision loss.
3. **Explicit Schemas and Memory Efficiency**: Avoid relying on automatic dtype inference during data ingestion. Define explicit dictionary schemas (`category`, `Float64`, `int32`, `string`) to slash memory footprint by up to 10x and avoid silent object-array conversions.
4. **Resilient Production Inference**: Transformers must handle novel unseen categorical levels at inference time without raising uncaught exceptions (e.g., using `OneHotEncoder(handle_unknown="ignore")`).
5. **Property-Based Testing**: Unit tests assert invariant mathematical truths (such as zero-mean/unit-variance, matrix symmetry, positive semi-definiteness, non-negative distance metrics, and Monte Carlo power calibration) rather than brittle, hardcoded array fixtures.

---

## Repository Structure

```text
python-ml-libraries-lab/
├── conftest.py                   # Global pytest fixtures and sys.path resolution
├── pytest.ini                    # Test runner configuration and filter warnings
├── requirements.txt              # Pinned production dependencies
│
├── data/
│   └── penguins.csv              # Palmer Penguins reference dataset (CC0)
│
├── labs/                         # Production modules and execution entry points
│   ├── chapter_01_numpy/         # Chapter 1: Numerical computing primitives
│   │   ├── pipeline.py           # Standardizer, pairwise L2 kernels, Ridge solver
│   │   └── run_pipeline.py       # CLI runner with execution benchmarks
│   ├── chapter_02_pandas/        # Chapter 2: Data engineering & validation
│   │   └── pipeline.py           # Ingestion, cleaning, feature engineering, contract gate
│   ├── chapter_03_matplotlib/    # Chapter 3: Visualization & diagnostic curves
│   │   ├── learning_curve.py     # Composable learning curve helper with error bands
│   │   └── run.py                # Headless generation of diagnostic figures
│   ├── chapter_04_seaborn/       # Chapter 4: Statistical EDA & anomaly detection
│   │   └── eda.py                # Simpson's paradox detection & collinearity filter
│   ├── chapter_05_sklearn/       # Chapter 5: End-to-end ML pipelines
│   │   ├── pipeline.py           # ColumnTransformer, GridSearchCV, leak-free evaluation
│   │   └── run.py                # End-to-end model evaluation runner
│   └── chapter_06_scipy/         # Chapter 6: Scientific computing & experimentation
│       └── ab_test.py            # Welch t-test, Cohen's d, and power sample sizing
│
├── tests/                        # 43 property-based pytest test cases
│   ├── test_ch01_numpy_pipeline.py
│   ├── test_ch02_pandas_pipeline.py
│   ├── test_ch03_learning_curve.py
│   ├── test_ch04_eda.py
│   ├── test_ch05_sklearn_pipeline.py
│   └── test_ch06_ab_test.py
│
├── verify/                       # Verification scripts for empirical verification
│   ├── ch01.py                   # Vectorization benchmarks and numerical precision
│   ├── ch02.py                   # Memory comparisons (category vs object) and joins
│   ├── ch03.py                   # Matplotlib object-oriented pipeline verification
│   ├── ch04.py                   # Automated Simpson's paradox reversal tests
│   ├── ch05.py                   # Data leakage demonstration and model comparison
│   └── ch06.py                   # SciPy Cholesky benchmarks, KS drift, and optimization
│
└── tools/                        # Utility scripts
    ├── add_index_entries.py      # Automated index generator
    └── prepare_cover_image.py    # Cover image preparation and color grading
```

---

## Detailed Chapter Modules & Engineering Highlights

### Chapter 1: NumPy, Foundation of Numerical Computing
* **Source**: [`labs/chapter_01_numpy/pipeline.py`](labs/chapter_01_numpy/pipeline.py)
* **Runner**: [`labs/chapter_01_numpy/run_pipeline.py`](labs/chapter_01_numpy/run_pipeline.py)
* **Test Suite**: [`tests/test_ch01_numpy_pipeline.py`](tests/test_ch01_numpy_pipeline.py)
* **Key Patterns**:
  * `Standardizer`: Out-of-place zero-mean unit-variance transformation with epsilon guarding (`1e-12`) to prevent `NaN` division on zero-variance columns.
  * `pairwise_sq_dists`: Vectorized squared Euclidean distance matrix computation via the expanded binomial identity $\|a - b\|^2 = \|a\|^2 - 2a^T b + \|b\|^2$, transforming an $O(N \cdot M \cdot D)$ triple loop into three BLAS Level 3 matrix calls.
  * `ridge_fit`: Regularized least squares solved via Cholesky / LU system factorization ($(X^T X + \alpha I) w = X^T y$) using `np.linalg.solve`, avoiding explicit matrix inversion.

### Chapter 2: Pandas, Data Manipulation & Contract Validation
* **Source**: [`labs/chapter_02_pandas/pipeline.py`](labs/chapter_02_pandas/pipeline.py)
* **Test Suite**: [`tests/test_ch02_pandas_pipeline.py`](tests/test_ch02_pandas_pipeline.py)
* **Key Patterns**:
  * **Strict Typing**: Declarative schema mapping via `DTYPES` to ensure zero memory waste and prevent string object degradation.
  * **Informative Imputation**: Preserving missingness signal with binary indicator columns (`units_imputed`) alongside median imputation.
  * **Fan-Out Join Guard**: Validation of cardinality using `validate="many_to_one"` during table joins to fail loudly on duplicated dimension keys.
  * **Composite Contract Gate**: Accumulative non-raising validation (`validate(...)`) reporting missing columns, unexpected negative numbers, duplicate primary keys, and null rate spikes in a single operational audit pass.

### Chapter 3: Matplotlib, Data Visualization Fundamentals
* **Source**: [`labs/chapter_03_matplotlib/learning_curve.py`](labs/chapter_03_matplotlib/learning_curve.py)
* **Runner**: [`labs/chapter_03_matplotlib/run.py`](labs/chapter_03_matplotlib/run.py)
* **Test Suite**: [`tests/test_ch03_learning_curve.py`](tests/test_ch03_learning_curve.py)
* **Key Patterns**:
  * **Composable OO Architecture**: Plotting functions accept an optional `ax: matplotlib.axes.Axes` parameter and return the tuple `(ax, sizes, train_mean, val_mean)` to allow headless integration into report grids.
  * **Testable Artists**: Unit tests inspect underlying artist collections directly (labels, line bounds, and confidence interval polygon bands) without fragile pixel rendering comparisons.
  * **Diagnostic Annotation**: Dynamic calculation and annotation of generalization gaps $(\text{score}_{\text{train}} - \text{score}_{\text{val}})$ for detecting variance/bias trade-offs.

### Chapter 4: Seaborn, Statistical Data Visualization & EDA
* **Source**: [`labs/chapter_04_seaborn/eda.py`](labs/chapter_04_seaborn/eda.py)
* **Test Suite**: [`tests/test_ch04_eda.py`](tests/test_ch04_eda.py)
* **Key Patterns**:
  * **Simpson's Paradox Detector**: `check_simpson` detects statistical subgroup sign reversals by comparing the pooled Pearson correlation $r_{\text{pooled}}$ against subgroup correlations $r_g$.
  * **Multicollinearity Screening**: `find_redundant_pairs` extracts highly correlated numeric feature pairs above a configurable threshold (e.g. $|r| \ge 0.90$) for dimensional pruning.
  * **Structured EDA Report**: `EdaReport` dataclass encapsulating shape, null distributions, five-number numeric summaries, and anomaly alerts.

### Chapter 5: Scikit-learn, Classical Machine Learning
* **Source**: [`labs/chapter_05_sklearn/pipeline.py`](labs/chapter_05_sklearn/pipeline.py)
* **Runner**: [`labs/chapter_05_sklearn/run.py`](labs/chapter_05_sklearn/run.py)
* **Test Suite**: [`tests/test_ch05_sklearn_pipeline.py`](tests/test_ch05_sklearn_pipeline.py)
* **Key Patterns**:
  * **Leak-Free Composition**: `ColumnTransformer` embedded directly inside a `Pipeline` passed to `GridSearchCV`, ensuring imputation medians and scaling parameters are computed strictly on training folds.
  * **Production Categorical Encoding**: `OneHotEncoder(handle_unknown="ignore", drop="first")` to ensure inference does not crash when unobserved categorical levels arrive in production.
  * **Evaluation Dataclass**: Single-pass execution returning a fitted `Pipeline` and an `Evaluation` container holding CV AUC, held-out Test AUC, and classification report metrics.

### Chapter 6: SciPy, Scientific Computing & Statistical Inference
* **Source**: [`labs/chapter_06_scipy/ab_test.py`](labs/chapter_06_scipy/ab_test.py)
* **Test Suite**: [`tests/test_ch06_ab_test.py`](tests/test_ch06_ab_test.py)
* **Key Patterns**:
  * **Rigorous A/B Testing**: Welch's t-test (`equal_var=False`) calculating both confidence intervals and standardized effect size (Cohen's $d$).
  * **Interval-Based Significance**: Significance is evaluated as the 95% confidence interval strictly excluding zero ($[CI_{\text{low}}, CI_{\text{high}}] \not\ni 0$) rather than relying purely on p-value rituals.
  * **Power and Sample Size Calculation**: Analytical closed-form sample size calculation ($N = 2 \cdot [ (z_{\alpha/2} + z_\beta) \cdot \sigma / \delta ]^2$) validated through Monte Carlo empirical power simulations.

---

## Environment Setup & Installation

### Prerequisites
* Python 3.10, 3.11, 3.12, or 3.13
* Virtual environment manager (`venv`, `uv`, or `conda`)

### Step 1: Clone and Create Virtual Environment

```bash
# Clone the repository
git clone https://github.com/lamhotsiagian/python-ml-libraries-lab.git
cd python-ml-libraries-lab

# Create and activate a clean virtual environment
python3 -m venv .venv
source .venv/bin/activate    # On Windows: .venv\Scripts\activate
```

### Step 2: Install Pinned Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Verified Dependency Manifest

| Package | Version | Primary Responsibility |
| :--- | :--- | :--- |
| `numpy` | `2.4.4` | Vectorized numerical primitives, array buffers, BLAS/LAPACK operations |
| `pandas` | `3.0.2` | Dataframe manipulation, schema definition, join validation, feature extraction |
| `matplotlib` | `3.10.9` | Object-oriented plotting engine, diagnostic figures, learning curves |
| `seaborn` | `0.13.2` | Statistical data visualization, bivariate distributions, EDA audits |
| `scikit-learn` | `1.8.0` | Pipeline composition, estimators, model selection, metrics |
| `scipy` | `1.17.1` | Hypothesis testing, distribution modeling, optimization, signal analysis |
| `pytest` | `>=8.0` | Property-based unit and integration test suite |

---

## Running the Test Suite

Run the full pytest suite across all six chapters:

```bash
pytest
```

To run with verbose output and test execution timings:

```bash
pytest -v --durations=10
```

To execute a specific chapter's test suite:

```bash
# NumPy invariants
pytest tests/test_ch01_numpy_pipeline.py

# Pandas data quality & contracts
pytest tests/test_ch02_pandas_pipeline.py

# Matplotlib composable figures
pytest tests/test_ch03_learning_curve.py

# Seaborn EDA & Simpson's paradox
pytest tests/test_ch04_eda.py

# Scikit-learn leak-free pipelines & serialization
pytest tests/test_ch05_sklearn_pipeline.py

# SciPy A/B testing & sample size power
pytest tests/test_ch06_ab_test.py
```

---

## Running the Laboratory Pipelines

Each chapter features standalone executable modules that can be executed directly:

```bash
# Chapter 1: Numerical scaling, distance kernel, and ridge solver
python -m labs.chapter_01_numpy.run_pipeline

# Chapter 3: Model learning curve calculation and PDF figure generation
python -m labs.chapter_03_matplotlib.run

# Chapter 5: Full classification pipeline with GridSearchCV and model evaluation
python -m labs.chapter_05_sklearn.run
```

---

## Running the Verification Scripts

The `verify/` directory contains verification scripts that benchmark performance, demonstrate data leakage hazards, and output empirical metrics:

```bash
# Chapter 1: Vectorization speedups (Python loop vs BLAS dot) & contiguity
python verify/ch01.py

# Chapter 2: Object vs Categorical memory benchmarks (up to 10x savings) & CoW
python verify/ch02.py

# Chapter 3: Figure generation & multi-axes layout verification
python verify/ch03.py

# Chapter 4: Automated Simpson's paradox reversal verification
python verify/ch04.py

# Chapter 5: Data leakage empirical demo (leaky CV vs honest pipeline)
python verify/ch05.py

# Chapter 6: Cholesky vs inv benchmark, KS drift detection, & portfolio optimization
python verify/ch06.py
```

---

## Senior Engineer's Production Checklist & Anti-Patterns

When reviewing machine learning code, ensure your team avoids these critical production anti-patterns:

| Area | ❌ Anti-Pattern | ✅ Senior Production Pattern |
| :--- | :--- | :--- |
| **NumPy** | Using Python loops or `for` comprehensions over array elements. | Express operations as vectorized array expressions backed by Level 3 BLAS. |
| **NumPy** | Computing matrix inverse `np.linalg.inv(X.T @ X)` to solve linear models. | Solve systems directly via `np.linalg.solve` or `scipy.linalg.cho_solve`. |
| **Pandas** | Relying on default `object` dtype for strings and categorical fields. | Declare explicit `category` or PyArrow string types to cut memory by 80%+. |
| **Pandas** | Joining tables without validating key cardinality (`df.merge(...)`). | Always declare `validate="many_to_one"` or `validate="one_to_one"` to stop row explosion. |
| **Matplotlib** | Using the global state machine `plt.plot()` across modular functions. | Pass explicit `ax: matplotlib.axes.Axes` objects to make visual functions composable and testable. |
| **Seaborn** | Concluding bivariate trends without checking for confounding group variables. | Run automated conditional correlation checks to guard against Simpson's Paradox. |
| **Scikit-learn**| Calling `fit_transform()` on the entire dataset prior to splitting / cross-validation. | Encapsulate all preprocessors inside a `Pipeline` so parameters are learned only on training folds. |
| **Scikit-learn**| Deploying models with separate preprocessing scripts and weights. | Serialize the entire fitted `Pipeline` as a single atomic artifact via `joblib`. |
| **SciPy** | Deciding A/B experiment outcomes solely on $p < 0.05$ thresholding. | Inspect confidence intervals of the difference and report standardized Cohen's $d$ effect sizes. |
| **SciPy** | Launching an experiment without pre-calculating required sample sizes. | Calculate statistical power and minimum detectable effect (MDE) before data collection. |

---

## License & Attribution

This repository is maintained as an open engineering reference under the MIT License.

* **Author**: Lamhot Siagian
* **Organization**: AI Engineering Insider
* **Website**: [https://aiengineeringinsider.com](https://aiengineeringinsider.com)
* **Book Project**: *Python for Machine Learning: The Core Libraries Cheat Sheet*
# python-ml-libraries-lab
