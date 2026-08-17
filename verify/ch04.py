"""Chapter 4 (Seaborn) -- builds every figure printed in the chapter."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

OUT, DATA = "figures", "data"
os.makedirs(OUT, exist_ok=True)
os.makedirs(DATA, exist_ok=True)

BRONZE, DEEP, ROSE, TEAL, SAND, INK, GREY = (
    "#9C6239", "#6B3F22", "#9A5A5E", "#4E7C6B", "#C7A890", "#2A1E18", "#6E6259")
PALETTE = [BRONZE, TEAL, ROSE]

CSV = f"{DATA}/penguins.csv"
if not os.path.exists(CSV):
    sns.load_dataset("penguins").to_csv(CSV, index=False)
penguins = pd.read_csv(CSV)

sns.set_theme(style="whitegrid", palette=PALETTE, font_scale=0.85,
              rc={"axes.edgecolor": GREY, "grid.color": "#E0D5C9",
                  "axes.labelcolor": INK, "text.color": INK,
                  "xtick.color": GREY, "ytick.color": GREY,
                  "figure.facecolor": "white", "savefig.dpi": 200})

print("shape:", penguins.shape)
print(penguins.dtypes.to_string())
print("\nmissing:\n", penguins.isna().sum().to_string())
print("\nspecies x island:\n", pd.crosstab(penguins["species"], penguins["island"]).to_string())
print("\ndescribe:\n", penguins.describe().round(2).to_string())

clean = penguins.dropna().reset_index(drop=True)
print("\nrows after dropna:", len(clean), "of", len(penguins))

# ------------------------------------------------------------ distributions -
fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.6), constrained_layout=True)
sns.histplot(data=clean, x="flipper_length_mm", hue="species", kde=True,
             element="step", ax=axes[0, 0], legend=True)
axes[0, 0].set_title("histplot with kde: flipper length")
sns.kdeplot(data=clean, x="body_mass_g", hue="species", fill=True,
            alpha=0.35, ax=axes[0, 1])
axes[0, 1].set_title("kdeplot: body mass")
sns.boxplot(data=clean, x="species", y="bill_length_mm", ax=axes[1, 0], hue="species", legend=False)
axes[1, 0].set_title("boxplot: bill length by species")
sns.violinplot(data=clean, x="species", y="bill_depth_mm", ax=axes[1, 1],
               hue="species", legend=False, inner="quart")
axes[1, 1].set_title("violinplot: bill depth by species")
fig.savefig(f"{OUT}/ch04_distributions.pdf", bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------- Simpson's paradox ------
fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), constrained_layout=True)
sns.regplot(data=clean, x="bill_length_mm", y="bill_depth_mm", ax=axes[0],
            scatter_kws=dict(s=14, alpha=0.6, color=BRONZE), line_kws=dict(color=DEEP))
axes[0].set_title("Pooled: negative slope")
sns.scatterplot(data=clean, x="bill_length_mm", y="bill_depth_mm",
                hue="species", style="species", s=22, ax=axes[1])
for sp, colour in zip(clean["species"].unique(), PALETTE):
    sub = clean[clean["species"] == sp]
    sns.regplot(data=sub, x="bill_length_mm", y="bill_depth_mm", ax=axes[1],
                scatter=False, line_kws=dict(color=colour, lw=1.4), ci=None)
axes[1].set_title("Within species: positive slope")
fig.savefig(f"{OUT}/ch04_simpson.pdf", bbox_inches="tight")
plt.close(fig)

r_all, p_all = stats.pearsonr(clean["bill_length_mm"], clean["bill_depth_mm"])
print(f"\npooled pearson r = {r_all:.3f} (p = {p_all:.2e})")
for sp in sorted(clean["species"].unique()):
    sub = clean[clean["species"] == sp]
    r, p = stats.pearsonr(sub["bill_length_mm"], sub["bill_depth_mm"])
    print(f"  {sp:<10} n={len(sub):3d}  r = {r:+.3f}  (p = {p:.2e})")

# ------------------------------------------------------------- categorical --
fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.6), constrained_layout=True)
sns.countplot(data=clean, x="species", hue="sex", ax=axes[0])
axes[0].set_title("countplot")
sns.barplot(data=clean, x="species", y="body_mass_g", hue="sex",
            errorbar=("ci", 95), ax=axes[1])
axes[1].set_title("barplot: mean + 95% CI")
sns.stripplot(data=clean, x="species", y="body_mass_g", hue="species",
              legend=False, alpha=0.55, size=3, ax=axes[2])
axes[2].set_title("stripplot: every observation")
for ax in axes:
    ax.tick_params(axis="x", labelsize=7)
fig.savefig(f"{OUT}/ch04_categorical.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- heatmap ---
numeric = clean.select_dtypes("number")
corr = numeric.corr()
print("\ncorrelation matrix:\n", corr.round(3).to_string())
fig, ax = plt.subplots(figsize=(4.6, 3.6), constrained_layout=True)
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="copper_r",
            vmin=-1, vmax=1, center=0, linewidths=0.6, linecolor="white",
            cbar_kws=dict(shrink=0.75), ax=ax, annot_kws=dict(size=7))
ax.set_title("Correlation heatmap (lower triangle)")
fig.savefig(f"{OUT}/ch04_heatmap.pdf", bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------------------- pairplot ---
g = sns.pairplot(clean, hue="species", diag_kind="kde", corner=True,
                 plot_kws=dict(s=10, alpha=0.6), height=1.5)
g.figure.suptitle("pairplot, corner layout", y=1.01, fontsize=10)
g.figure.savefig(f"{OUT}/ch04_pairplot.pdf", bbox_inches="tight")
plt.close(g.figure)

# ------------------------------------------------------------ FacetGrid -----
g = sns.relplot(data=clean, x="flipper_length_mm", y="body_mass_g",
                hue="sex", col="species", kind="scatter", height=2.0,
                aspect=1.05, s=18, facet_kws=dict(sharex=True, sharey=True))
g.figure.savefig(f"{OUT}/ch04_facet.pdf", bbox_inches="tight")
plt.close(g.figure)

# ------------------------------------------------------------- jointplot ----
g = sns.jointplot(data=clean, x="flipper_length_mm", y="body_mass_g",
                  hue="species", height=3.4, s=16, alpha=0.7)
g.figure.savefig(f"{OUT}/ch04_joint.pdf", bbox_inches="tight")
plt.close(g.figure)

# ------------------------------------------------------- group summaries ----
summary = clean.groupby("species").agg(
    n=("body_mass_g", "size"),
    mass_mean=("body_mass_g", "mean"),
    mass_sd=("body_mass_g", "std"),
    flipper_mean=("flipper_length_mm", "mean"),
    bill_len_mean=("bill_length_mm", "mean"),
).round(1)
print("\ngroup summary:\n", summary.to_string())

print("\nfigures:", sorted(f for f in os.listdir(OUT) if f.startswith("ch04")))
print("seaborn version:", sns.__version__)
