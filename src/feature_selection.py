import pandas as pd
import numpy as np

import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns

def apply_chisquare(X_col, y, var, alpha=0.05):
    df_observed = pd.crosstab(y, X_col)
    chi2, p, dof, expected = stats.chi2_contingency(df_observed.values)
    if p < alpha:
        result = f"{var} is IMPORTANT for prediction  (p={p:.4f})"
    else:
        result = f"{var} is NOT an important predictor — discard  (p={p:.4f})"
    print(result)
    return p < alpha

def apply_chiquare_bonferroni(X_train, y_train, features:list, alpha=0.05):
    ALPHA = alpha / len(features)

    rows = []
    for var in features:
        table = pd.crosstab(y_train, X_train[var])
        chi2, p, dof, expected = stats.chi2_contingency(table.values)
        rows.append(
            {
                "feature": var,
                "p_value": round(p, 4),
                "min_expected": round(expected.min(), 1),  # chi2 is reliable if >= 5
                "significant_bonferroni": p < ALPHA,
            }
        )

    drug_summary = pd.DataFrame(rows).set_index("feature").sort_values("p_value")

    return drug_summary

def apply_variance(X_train_col, var_name):
    variance = X_train_col.var()
    print(f"{var_name:45s}: {variance:.4f}")
    return variance

def cor_heatmap(cor, title="Spearman correlation matrix"):
    fig, ax = plt.subplots(figsize=(14, 11))
    mask = np.triu(np.ones_like(cor, dtype=bool))
    sns.heatmap(
        cor, mask=mask, annot=True, fmt=".1f",
        cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        linewidths=0.3, ax=ax, annot_kws={"size": 7}
    )
    ax.set_title(title, fontsize=12)
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------------------------
# Categorical non-drug columns (Paulo): relevance screening against the target
# ---------------------------------------------------------------------------


def _pool_rare(x, rare_share):
    """Return (x as str with levels under rare_share replaced by "_rare", sorted pooled names)."""
    x = x.astype(str)
    share = x.value_counts(normalize=True)
    rare = sorted(share.index[share < rare_share])
    return x.where(~x.isin(rare), "_rare"), rare


def chi_square_vs_target(X, y, columns, alpha=0.05, rare_share=0.01):
    """Screen categorical columns against a 0/1 target with a chi-square test.

    For each column: the levels under rare_share of the rows are pooled into one
    level, "_rare" (for the test only; X is not changed); then the chi-square
    test of independence on the crosstab with y (without Yates' continuity
    correction), and the Bonferroni pass.

    Verdict: "keep" if p < alpha / len(columns) (Bonferroni), else "drop". The
    same rule as the team's drug selection.

    Why Bonferroni: one test is run per column, so the chance of at least one
    false "significant" result grows with the number of columns. Dividing alpha
    by the number of columns keeps that chance at about alpha overall.

    Why pooling: the chi-square approximation needs expected counts of at least
    5 in every cell. Levels with very few rows (some have fewer than 15) break
    that; pooling them keeps their information in one level. min_expected and
    reliable show whether the test is still reliable after pooling.

    rate_spread_pp: the highest minus the lowest target rate among the levels
    with at least rare_share of the rows, in percentage points. With about
    60,000 training rows even tiny differences are significant, so this gives a
    readable size of the effect next to the p-value. It is shown for
    information, not used as a rule. The pooled "_rare" level is left out of
    the spread (it is still in the chi-square): a level of a few rows has a
    very noisy rate (e.g. 2 rows, both readmitted = 100%), which would make the
    spread show that noise instead of the column's main levels. NaN if no level
    reaches rare_share.

    Args:
        X: table with the columns to screen. Not modified.
        y: Series of 0/1 with the same index as X. Not modified.
        columns: the columns to screen.
        alpha: significance level before the Bonferroni correction (0.05).
        rare_share: levels with a smaller share of rows are pooled (0.01).

    Returns:
        A DataFrame indexed by column, in the order given, with: levels,
        levels_pooled (list of the pooled level names), chi2, dof, p_value,
        bonferroni_cutoff, bonferroni_pass, rate_spread_pp, min_expected,
        reliable (min_expected >= 5) and verdict.

    Raises:
        ValueError: if y has values other than 0 and 1 (or missing), or does
            not have the same index as X.
    """
    if not y.isin([0, 1]).all():
        bad = sorted(map(str, y[~y.isin([0, 1])].unique()))
        raise ValueError(f"chi_square_vs_target: y must be 0/1, found {bad}")
    if not y.index.equals(X.index):
        raise ValueError("chi_square_vs_target: X and y must have the same index")

    cutoff = alpha / len(columns)
    rows = []
    for col in columns:
        x, rare = _pool_rare(X[col], rare_share)
        table = pd.crosstab(x, y)
        if min(table.shape) < 2:
            chi2, p, dof, min_expected = 0.0, 1.0, 0, np.nan
        else:
            chi2, p, dof, expected = stats.chi2_contingency(table.values, correction=False)
            min_expected = expected.min()
        rates = y.groupby(x).mean().drop("_rare", errors="ignore")  # non-rare levels only
        passed = p < cutoff
        rows.append(
            {
                "column": col,
                "levels": int(X[col].astype(str).nunique()),
                "levels_pooled": rare,
                "chi2": float(chi2),
                "dof": int(dof),
                "p_value": float(p),
                "bonferroni_cutoff": cutoff,
                "bonferroni_pass": bool(passed),
                "rate_spread_pp": float((rates.max() - rates.min()) * 100),
                "min_expected": float(min_expected),
                "reliable": bool(min_expected >= 5),
                "verdict": "keep" if passed else "drop",
            }
        )
    return pd.DataFrame(rows).set_index("column")


def agreement_rate(a, b):
    """Share of rows where two 0/1 columns have the same value.

    Used for the redundancy rule: two binary columns that agree on (almost)
    every row (>= 95%) carry the same information, so one of them is enough.

    Args:
        a, b: Series of 0/1 with the same index. Not modified.

    Returns:
        The share of rows where a == b, as a float between 0 and 1.

    Raises:
        ValueError: if a or b has values other than 0 and 1 (or missing), or
            they do not have the same index.
    """
    for name, s in (("a", a), ("b", b)):
        if not s.isin([0, 1]).all():
            bad = sorted(map(str, s[~s.isin([0, 1])].unique()))
            raise ValueError(f"agreement_rate: {name} must be 0/1, found {bad}")
    if not a.index.equals(b.index):
        raise ValueError("agreement_rate: a and b must have the same index")
    return float((a.astype(int) == b.astype(int)).mean())
