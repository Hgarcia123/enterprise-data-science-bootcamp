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