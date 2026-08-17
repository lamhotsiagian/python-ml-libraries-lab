"""Chapter 3 (Matplotlib) -- builds every figure printed in the chapter."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = "figures"
import os
os.makedirs(OUT, exist_ok=True)

# Book palette, sampled from the cover photograph.
BRONZE, DEEP, ROSE, TEAL, SAND, INK, GREY = (
    "#9C6239", "#6B3F22", "#9A5A5E", "#4E7C6B", "#C7A890", "#2A1E18", "#6E6259")

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GREY,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": GREY,
    "ytick.color": GREY,
    "grid.color": "#E0D5C9",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "figure.facecolor": "white",
})

data = load_wine(as_frame=True)
df = data.frame
print("wine shape:", df.shape)
print("classes:", data.target_names.tolist(), np.bincount(df["target"]).tolist())

# ---------------------------------------------------------------- anatomy ---
fig, ax = plt.subplots(figsize=(6.4, 3.2), constrained_layout=True)
x = np.linspace(0, 10, 200)
ax.plot(x, np.sin(x), color=BRONZE, lw=1.8, label="signal")
ax.plot(x, np.sin(x) + 0.25 * np.cos(4 * x), color=TEAL, lw=1.2, ls="--", label="observed")
ax.set_title("Figure title (set_title)")
ax.set_xlabel("x axis label (set_xlabel)")
ax.set_ylabel("y axis label")
ax.legend(loc="upper right")
ax.grid(True, axis="y", alpha=0.7)
ax.annotate("annotate()", xy=(4.7, 1.0), xytext=(6.2, 1.45),
            arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.1), color=ROSE)
ax.text(0.3, -1.45, "Axes: the plotting area", color=GREY, style="italic")
fig.suptitle("Figure: the whole canvas (fig.suptitle)", color=DEEP, fontweight="bold")
fig.savefig(f"{OUT}/ch03_anatomy.pdf", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------ chart types ---
fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.8), constrained_layout=True)

ax = axes[0, 0]
for cls, colour in zip(range(3), (BRONZE, TEAL, ROSE)):
    ax.hist(df.loc[df["target"] == cls, "alcohol"], bins=12, alpha=0.65,
            color=colour, label=data.target_names[cls])
ax.set_title("Histogram: alcohol by class")
ax.set_xlabel("alcohol (% vol)"); ax.set_ylabel("count"); ax.legend(fontsize=7)

ax = axes[0, 1]
sc = ax.scatter(df["flavanoids"], df["color_intensity"], c=df["target"],
                cmap="copper", s=16, alpha=0.85, edgecolor="none")
ax.set_title("Scatter: two features, coloured by class")
ax.set_xlabel("flavanoids"); ax.set_ylabel("color_intensity")

ax = axes[1, 0]
groups = [df.loc[df["target"] == c, "proline"].to_numpy() for c in range(3)]
bp = ax.boxplot(groups, tick_labels=list(data.target_names), patch_artist=True, widths=0.55)
for patch, colour in zip(bp["boxes"], (BRONZE, TEAL, ROSE)):
    patch.set_facecolor(colour); patch.set_alpha(0.55); patch.set_edgecolor(DEEP)
for median in bp["medians"]:
    median.set_color(DEEP); median.set_linewidth(1.4)
ax.set_title("Box plot: proline by class"); ax.set_ylabel("proline")
ax.tick_params(axis="x", labelsize=7)

ax = axes[1, 1]
means = df.groupby("target")["magnesium"].mean()
errs = df.groupby("target")["magnesium"].std()
ax.bar(list(data.target_names), means, yerr=errs, capsize=3,
       color=[BRONZE, TEAL, ROSE], alpha=0.8, edgecolor=DEEP, linewidth=0.7)
ax.set_title("Bar: mean magnesium, 1 SD error bars"); ax.set_ylabel("magnesium")
ax.tick_params(axis="x", labelsize=7)

fig.savefig(f"{OUT}/ch03_charts.pdf", bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------------- learning curve ---
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.05))
sizes, train_scores, val_scores = learning_curve(
    model, df.drop(columns="target"), df["target"],
    train_sizes=np.linspace(0.15, 1.0, 8), cv=5, scoring="accuracy",
    random_state=0, shuffle=True, n_jobs=1)

tr_m, tr_s = train_scores.mean(1), train_scores.std(1)
va_m, va_s = val_scores.mean(1), val_scores.std(1)
print("\nlearning curve (train sizes):", sizes.tolist())
print("train mean:", np.round(tr_m, 4).tolist())
print("val   mean:", np.round(va_m, 4).tolist())
print("final gap :", round(float(tr_m[-1] - va_m[-1]), 4))

fig, ax = plt.subplots(figsize=(6.0, 3.2), constrained_layout=True)
ax.plot(sizes, tr_m, "o-", color=BRONZE, lw=1.8, ms=4, label="training accuracy")
ax.fill_between(sizes, tr_m - tr_s, tr_m + tr_s, color=BRONZE, alpha=0.16)
ax.plot(sizes, va_m, "s--", color=TEAL, lw=1.8, ms=4, label="validation accuracy")
ax.fill_between(sizes, va_m - va_s, va_m + va_s, color=TEAL, alpha=0.16)
ax.set_xlabel("training samples"); ax.set_ylabel("accuracy")
ax.set_title("Learning curve, logistic regression (C = 0.05), 5-fold CV")
ax.set_ylim(0.70, 1.02); ax.grid(True, alpha=0.7); ax.legend(loc="lower right")
ax.annotate(f"final gap = {tr_m[-1] - va_m[-1]:.3f}",
            xy=(sizes[-1], va_m[-1]), xytext=(sizes[len(sizes)//2], 0.78),
            arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.0), color=ROSE, fontsize=8)
fig.savefig(f"{OUT}/ch03_learning_curve.pdf", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------- scale / dual axis trap ---
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), constrained_layout=True)
labels = ["A", "B", "C", "D"]
values = [98.0, 99.0, 99.5, 100.0]
axes[0].bar(labels, values, color=BRONZE, alpha=0.85)
axes[0].set_ylim(97.5, 100.2)
axes[0].set_title("Truncated axis: differences look huge")
axes[1].bar(labels, values, color=TEAL, alpha=0.85)
axes[1].set_ylim(0, 105)
axes[1].set_title("Zero baseline: differences are tiny")
for ax in axes:
    ax.set_ylabel("score (%)"); ax.grid(True, axis="y", alpha=0.6)
fig.savefig(f"{OUT}/ch03_axis_trap.pdf", bbox_inches="tight")
plt.close(fig)

print("\nfigures written:", sorted(os.listdir(OUT)))
print("rcParams backend:", matplotlib.get_backend())
print("matplotlib version:", matplotlib.__version__)
