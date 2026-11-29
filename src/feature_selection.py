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


def cramers_v(x, y):
    """Cramér's V between two categorical variables.

    V = sqrt(chi2 / (n * (min(r, c) - 1))), where chi2 is the Pearson chi-square
    of the r x c crosstab of x and y (without Yates' continuity correction) and n
    is the number of rows. The standard formula, with no bias correction.

    0 means no association and 1 a perfect one. Unlike the p-value, V does not
    grow with the number of rows, so it measures how strong an association is.

    Args:
        x, y: two Series with the same index (any values; NaN rows are left out
            by the crosstab).

    Returns:
        V as a float. 0.0 if either variable has a single level (no association
        can be measured).
    """
    table = pd.crosstab(x, y)
    k = min(table.shape) - 1
    if k < 1:
        return 0.0
    chi2 = stats.chi2_contingency(table.values, correction=False)[0]
    return float(np.sqrt(chi2 / (table.values.sum() * k)))


def _pool_rare(x, rare_share):
    """Return (x as str with levels under rare_share replaced by "_rare", sorted pooled names)."""
    x = x.astype(str)
    share = x.value_counts(normalize=True)
    rare = sorted(share.index[share < rare_share])
    return x.where(~x.isin(rare), "_rare"), rare


def chi_square_vs_target(X, y, columns, alpha=0.05, min_v=0.02, rare_share=0.01):
    """Screen categorical columns against a 0/1 target: chi-square test and Cramér's V.

    For each column: the levels under rare_share of the rows are pooled into one
    level, "_rare" (for the test only; X is not changed); then the chi-square
    test of independence on the crosstab with y (no Yates' correction, as for V),
    the Bonferroni pass, Cramér's V and a verdict.

    Why Bonferroni: one test is run per column, so the chance of at least one
    false "significant" result grows with the number of columns. The cut-off is
    alpha / len(columns).

    Why Cramér's V: with about 60,000 training rows, even very small differences
    in the readmission rate are "significant". V measures the size of the
    association, so a significant column with V < min_v is flagged for review
    instead of kept.

    Why pooling: the chi-square approximation needs expected counts of at least
    5 in every cell. Levels with very few rows (some have fewer than 15) break
    that; pooling them keeps their information in one level. min_expected and
    reliable show whether the test is still reliable after pooling.

    Verdict:
        "keep"   - passes Bonferroni and V >= min_v
        "review" - passes Bonferroni but V < min_v
        "drop"   - does not pass Bonferroni

    Args:
        X: table with the columns to screen. Not modified.
        y: Series of 0/1 with the same index as X. Not modified.
        columns: the columns to screen.
        alpha: significance level before the Bonferroni correction (0.05).
        min_v: smallest Cramér's V that is not negligible (0.02).
        rare_share: levels with a smaller share of rows are pooled (0.01).

    Returns:
        A DataFrame indexed by column, in the order given, with: levels,
        levels_pooled (list of the pooled level names), chi2, dof, p_value,
        bonferroni_cutoff, bonferroni_pass, cramers_v, min_expected, reliable
        (min_expected >= 5) and verdict.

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
        v = cramers_v(x, y)
        passed = p < cutoff
        verdict = "drop" if not passed else ("keep" if v >= min_v else "review")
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
                "cramers_v": v,
                "min_expected": float(min_expected),
                "reliable": bool(min_expected >= 5),
                "verdict": verdict,
            }
        )
    return pd.DataFrame(rows).set_index("column")


def cramers_v_matrix(X, columns, rare_share=0.01):
    """Pairwise Cramér's V between categorical columns, to find redundant pairs.

    Each column is pooled as in `chi_square_vs_target` (levels under rare_share
    of the rows -> "_rare", for the calculation only; X is not changed), then V
    is computed for every pair with `cramers_v`. A high V means that knowing one
    column tells you most of the other, so keeping both adds little.

    Args:
        X: table with the columns. Not modified.
        columns: the columns to compare.
        rare_share: levels with a smaller share of rows are pooled (0.01).

    Returns:
        A square DataFrame (index and columns = columns, in that order),
        symmetric, with 1 on the diagonal and values in [0, 1].
    """
    pooled = {col: _pool_rare(X[col], rare_share)[0] for col in columns}
    out = pd.DataFrame(np.eye(len(columns)), index=list(columns), columns=list(columns))
    for i, a in enumerate(columns):
        for b in columns[i + 1:]:
            out.loc[a, b] = out.loc[b, a] = cramers_v(pooled[a], pooled[b])
    return out
