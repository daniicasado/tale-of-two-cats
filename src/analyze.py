"""
Analyze data/sessions.csv: summary table, figures and statistical tests.

Usage: python src/analyze.py
Outputs: figures/*.png and results/summary.txt
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files only, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.model_selection import KFold, cross_val_score
from sklearn.tree import DecisionTreeRegressor, export_text

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

CAT_LABEL = {"young": "Young cat (3 years)", "senior": "Senior cat (14 years)"}
TOYS = ["wand", "kicker", "ball"]
TOY_LABEL = {"wand": "Wand", "kicker": "Kicker", "ball": "Ball"}
SLOT_COLOR = {"morning": "#E8A33D", "evening": "#3D5A80"}
CAT_COLOR = {"young": "#2A9D8F", "senior": "#9B5DE5"}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})
FIG_WIDTH = 3.5

df = pd.read_csv(ROOT / "data" / "sessions.csv")

assert (df.groupby(["cat", "toy", "slot"]).size() == 5).all()
assert not df.isna().any().any()
assert df[["reaction_s", "active_play_s"]].le(300).all().all()
out = []  # lines of text that end up in results/summary.txt


# Summary table

# One row per cat x toy x time slot: how many sessions, and the average outcomes.
summary = (df.groupby(["cat", "toy", "slot"])
             .agg(n=("active_play_s", "size"),
                  active_mean=("active_play_s", "mean"),
                  active_sd=("active_play_s", "std"),
                  reaction_median=("reaction_s", "median"),
                  interactions_mean=("interactions", "mean"))
             .round(1))
out.append("Summary by cat, toy and time slot\n" + summary.to_string())
summary.to_csv(RES / "summary_table.csv")

# For each cat, keep the combination with the highest mean active play.
best = (summary.reset_index()
               .sort_values("active_mean", ascending=False)
               .groupby("cat").head(1))
out.append("\nBest combination per cat (mean active play)\n" + best.to_string(index=False))


# Figure 1: mean active play per toy and time slot, one panel per cat

fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 2.3), sharey=True)
x = np.arange(len(TOYS))
w = 0.4  # width of each bar; the two slots sit side by side around each toy
for ax, cat in zip(axes, ["young", "senior"]):
    for i, slot in enumerate(["morning", "evening"]):
        # Take this cat's rows for one slot, in the fixed toy order.
        s = summary.loc[cat].xs(slot, level="slot").reindex(TOYS)
        # (i - 0.5) * w shifts morning bars left and evening bars right.
        ax.bar(x + (i - 0.5) * w, s.active_mean, w, yerr=s.active_sd, capsize=3,
               color=SLOT_COLOR[slot], label=slot.capitalize())
    ax.set_xticks(x, [TOY_LABEL[t] for t in TOYS])
    ax.set_title(CAT_LABEL[cat])
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Active play (s of 300)")
axes[1].legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "fig1_active_play.png", dpi=200)


# Figure 2: reaction time vs active play

fig, ax = plt.subplots(figsize=(FIG_WIDTH, 2.3))
for cat, marker in [("young", "o"), ("senior", "s")]:
    d = df[df.cat == cat]
    ax.scatter(d.active_play_s, d.reaction_s, marker=marker, s=18, alpha=0.75,
               color=CAT_COLOR[cat], label=CAT_LABEL[cat])
ax.set_xlabel("Active play (s)")
ax.set_ylabel("Reaction time (s)")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "fig2_reaction_vs_play.png", dpi=200)


# Statistical tests per cat

# Active play is skewed (a few very long sessions), so the tests use log(1 + x),
# which makes the data closer to normal, as ANOVA assumes.
df["log_active"] = np.log1p(df.active_play_s)
for cat in ["young", "senior"]:
    d = df[df.cat == cat]
    # Two-way ANOVA: does active play depend on the toy, the slot, or their combination?
    # "C(...)" tells statsmodels to treat the column as categories, and "*" adds the interaction.
    model = smf.ols("log_active ~ C(toy) * C(slot)", data=d).fit()
    out.append(f"\nTwo-way ANOVA, {cat} cat (log active play)\n"
               + anova_lm(model, typ=2).round(4).to_string())
    # Tukey test: compares every pair of toys and says which differences are significant.
    out.append(f"\nTukey pairwise test between toys, {cat} cat\n"
               + str(pairwise_tukeyhsd(d.log_active, d.toy).summary()))

# Spearman correlation works on ranks, so it does not assume a linear relation.
corr = df[["reaction_s", "active_play_s", "interactions"]].corr(method="spearman").round(2)
out.append("\nSpearman correlations\n" + corr.to_string())

# Overall difference between the cats. Mann-Whitney compares two groups without
# assuming normal data, which suits the skewed active play times.
young = df[df.cat == "young"].active_play_s
senior = df[df.cat == "senior"].active_play_s
mw = mannwhitneyu(young, senior)
out.append(f"\nMann-Whitney young vs senior (active play): U={mw.statistic:.0f}, p={mw.pvalue:.2e}")
out.append("Active play range per cat\n"
           + df.groupby("cat").active_play_s.agg(["min", "median", "max"]).round(1).to_string())

# Trend over time: if a cat got bored of the toys (habituation), active play
# would go down as the weeks pass. Dates become day numbers so they can be ranked.
for cat in ["young", "senior"]:
    d = df[df.cat == cat]
    days = pd.to_datetime(d.date).map(pd.Timestamp.toordinal)
    r = spearmanr(days, d.active_play_s)
    out.append(f"Trend over time, {cat} cat: Spearman rho={r.correlation:.2f}, p={r.pvalue:.3f}")


# Decision tree: which factors best predict active play?

# The tree needs numbers, so each category becomes a 0/1 column (one-hot encoding).
X = pd.get_dummies(df[["cat", "toy", "slot"]]).astype(int)
# Depth 3 and at least 5 sessions per leaf keep the tree small and readable.
tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=5, random_state=0)
tree.fit(X, df.active_play_s)
out.append("\nDecision tree (max_depth=3) predicting active play\n"
           + export_text(tree, feature_names=list(X.columns), decimals=0))
# Feature importance: share of the total error reduction due to each variable.
imp = pd.Series(tree.feature_importances_, X.columns).sort_values(ascending=False).round(2)
out.append("Feature importances:\n" + imp.to_string())

# How well does the tree generalize? 5-fold cross-validation trains on 4/5 of the
# sessions and scores R^2 on the remaining 1/5, five times. Comparing it with a tree
# that only knows which cat it is shows how much the toy and slot add.
folds = KFold(5, shuffle=True, random_state=0)
cv_all = cross_val_score(tree, X, df.active_play_s, cv=folds, scoring="r2").mean()
X_cat = pd.get_dummies(df[["cat"]]).astype(int)
cv_cat = cross_val_score(tree, X_cat, df.active_play_s, cv=folds, scoring="r2").mean()
out.append(f"\nTree R^2: train={tree.score(X, df.active_play_s):.2f}, "
           f"5-fold CV={cv_all:.2f}, CV with cat only={cv_cat:.2f}")


# Practical gain of the recommended routine

# Compare the average session of each cat with the average under its best toy and slot.
for cat, (toy, slot) in {"young": ("wand", "evening"), "senior": ("kicker", "morning")}.items():
    d = df[df.cat == cat]
    best_mean = d[(d.toy == toy) & (d.slot == slot)].active_play_s.mean()
    out.append(f"{cat}: average {d.active_play_s.mean():.1f} s, {toy} in the {slot} "
               f"{best_mean:.1f} s (+{100 * (best_mean / d.active_play_s.mean() - 1):.0f}%)")

# Quick starts: sessions where the cat reacted within 30 s, and how long they lasted.
df["quick_start"] = df.reaction_s <= 30
out.append("\nShare of quick starts (reaction <= 30 s) and mean active play\n"
           + df.groupby(["cat", "quick_start"]).active_play_s.agg(["size", "mean"]).round(1).to_string())

# Contacts per minute of play: how intense the play is, independently of how long.
df["contacts_per_min"] = df.interactions / (df.active_play_s / 60)
out.append("\nContacts per minute of play\n"
           + df.groupby(["cat", "toy"]).contacts_per_min.mean().round(1).to_string())

(RES / "summary.txt").write_text("\n".join(out))
print("\n".join(out))
