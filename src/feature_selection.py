"""Feature-selection helpers: chi-square tests, variance, RFE, Lasso, tree importance and the 2-of-3 decision."""

import pandas as pd
import numpy as np

import scipy.stats as stats
from sklearn.linear_model import LogisticRegression, LassoCV

from sklearn.feature_selection import RFE
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import SEED


def apply_chisquare(X_col, y, var, alpha=0.05):
    """Chi-square test of one column against the target; print the verdict, return True if p < alpha."""
    df_observed = pd.crosstab(y, X_col)
    chi2, p, dof, expected = stats.chi2_contingency(df_observed.values)
    if p < alpha:
        result = f"{var} is IMPORTANT for prediction  (p={p:.4f})"
    else:
        result = f"{var} is NOT an important predictor — discard  (p={p:.4f})"
    print(result)
    return p < alpha

def apply_chiquare_bonferroni(X_train, y_train, features:list, alpha=0.05):
    """Chi-square test of each feature against the target, with a Bonferroni alpha (alpha / n features).

    Returns:
        A table with p_value (rounded to 4 decimals), min_expected (the test is reliable if
        >= 5) and significant_bonferroni, sorted by p_value.
    """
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
    """Print and return the variance of one column."""
    variance = X_train_col.var()
    print(f"{var_name:45s}: {variance:.4f}")
    return variance

def cor_heatmap(cor, title, figsize):
    """Draw the lower triangle of a correlation matrix as a heatmap."""
    fig, ax = plt.subplots(figsize=figsize)
    mask = np.triu(np.ones_like(cor, dtype=bool))
    sns.heatmap(
        cor, mask=mask, annot=True, fmt=".1f",
        cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        linewidths=0.3, ax=ax, annot_kws={"size": 7}
    )
    ax.set_title(title, fontsize=12)
    plt.tight_layout()
    plt.show()

def rfe_wrapper(X_train_scaled, y_train,n_features_to_select=None, max_iter=1000):
    """Recursive feature elimination with a balanced logistic regression; print the result, return the support mask."""

    #1-D array for training target data
    y_train = y_train["readmitted"]

    # Run RFE with Logistic Regression as the estimator
    rfe = RFE(
        estimator=LogisticRegression(max_iter=max_iter, random_state=SEED, class_weight='balanced'),
        n_features_to_select=n_features_to_select
    )
    rfe.fit(X_train_scaled, y_train)

    # Summarise results
    rfe_support = pd.Series(rfe.support_, index=X_train_scaled.columns)
    rfe_ranking = pd.Series(rfe.ranking_, index=X_train_scaled.columns)

    selected   = sorted(rfe_support[rfe_support].index.tolist())
    eliminated = sorted(rfe_support[~rfe_support].index.tolist())

    print(f"Selected ({len(selected)}):")
    for f in selected:
        print(f"  {f}")

    print(f"\nEliminated ({len(eliminated)}):")
    for f in eliminated:
        print(f"  {f}  (rank {rfe_ranking[f]})")

    return rfe_support

def variance_method(X_train_col, var_name):
    """Print and return the variance of one column."""
    variance = X_train_col.var()
    print(f"{var_name:45s}: {variance:.4f}")
    return variance

def lasso_regularization(X_train_scaled, y_train, cv, max_iter):
    """Fit LassoCV on the scaled training data (alpha chosen by cross-validation)."""

    #1-D array for training target data
    y_train = y_train["readmitted"]

    # Use only numerical features for Lasso
    X_train_lasso   = X_train_scaled.copy()

    # Fit LassoCV — alpha selected automatically via 5-fold CV
    lasso = LassoCV(cv=cv, random_state=SEED, max_iter=max_iter)
    lasso.fit(X_train_lasso, y_train)
    print(f"Best alpha selected by cross-validation: {lasso.alpha_:.6f}")

    return lasso

def lasso_coefficients(lasso:LassoCV, num_only_cols):
    """Plot and print the non-zero Lasso coefficients; return all coefficients, largest first."""
    
    lasso_coef = (
    pd.Series(lasso.coef_, index=num_only_cols)
    .sort_values(key=abs, ascending=False)
    )

    nonzero = lasso_coef[lasso_coef != 0]
    zeroed  = lasso_coef[lasso_coef == 0]

    # Plot non-zero coefficients
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ['#d9534f' if v < 0 else '#4a90d9' for v in nonzero.sort_values()]
    nonzero.sort_values().plot(kind='barh', ax=ax, color=colors)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_title('Lasso — Non-zero Coefficients (scaled features)', fontsize=12)
    ax.set_xlabel('Coefficient')
    plt.tight_layout()
    plt.show()

    print(f"\nNon-zero features ({len(nonzero)}):")
    print(nonzero.round(4).to_string())
    print(f"\nZeroed features ({len(zeroed)}): {list(zeroed.index)}")

    return lasso_coef

def decision_tree(X_train, X_val, y_train):
    """Fit a decision tree on train, plot its non-zero importances and return them.

    Boolean columns of X_train and X_val are converted to int in place.
    """
    from sklearn.tree import DecisionTreeClassifier

    # # One-hot encode the two remaining categorical features
    # remaining_cats = X_train.select_dtypes(include='object').columns.tolist()

    # X_train_dt = pd.get_dummies(X_train, columns=remaining_cats, drop_first=True)
    # X_val_dt = pd.get_dummies(X_val, columns=remaining_cats, drop_first=True)

    # X_val_dt = X_val_dt.reindex(columns=X_train.columns, fill_value=0)

    # Convert boolean dummy columns to int (pandas >=1.5 returns bool)
    bool_cols = X_train.select_dtypes(include='bool').columns
    X_train[bool_cols] = X_train[bool_cols].astype(int)
    X_val[bool_cols] = X_val[bool_cols].astype(int)

    print(f"Shape after encoding: {X_train.shape}")

    # Fit the decision tree on the training data only
    dt = DecisionTreeClassifier(random_state=SEED)
    dt.fit(X_train, y_train)

    # Extract and sort feature importances
    dt_importances = (
        pd.Series(dt.feature_importances_, index=X_train.columns)
        .sort_values(ascending=False)
    )

    # Plot — only features with importance > 0
    dt_nonzero = dt_importances[dt_importances > 0]

    fig, ax = plt.subplots(figsize=(10, 8))
    dt_nonzero.sort_values().plot(kind='barh', ax=ax, color='#4a90d9')
    ax.set_title('Decision Tree — Feature Importances', fontsize=12)
    ax.set_xlabel('Importance')
    plt.tight_layout()
    plt.show()

    print(f"Features with zero importance: {list(dt_importances[dt_importances == 0].index)}")

    return dt_importances
# Collapse dummy columns back to their original feature name for readability

def apply_feature_selection(df, df_val, dt_importances, rfe_support, lasso_coef, cols_keep, cols_remove=[], lvl_importance=0.01):
    """Keep the columns chosen by at least 2 of 3 methods (tree importance, RFE, Lasso).

    Columns in cols_remove are dropped regardless. Returns the train and validation tables
    without the dropped columns.
    """

    # Build a combined evidence table
    dt_keep_set = set(dt_importances[dt_importances >= lvl_importance].index)
    rfe_keep_set = set(rfe_support[rfe_support].index)
    lasso_keep_set = set(lasso_coef[lasso_coef != 0].index)

    rows = []
    for feat in cols_keep:
        # A feature is "in" a method if the feature itself OR any of its dummies is present
        in_dt =  True if feat in dt_keep_set else False
        in_rfe = True if feat in rfe_keep_set else False
        in_lasso = True if feat in lasso_keep_set else False  # lasso only used numerical originals

        count = sum([in_dt, in_rfe, in_lasso])
        decision = 'KEEP' if count >= 2 else 'REMOVE'

        #Custom Configuration to remove predictors
        #With validation from 2 or more methods

        if feat in cols_remove:
            decision = 'REMOVE'

        rows.append({'Feature': feat,
                    'DT': 'X' if in_dt    else '—',
                    'RFE': 'X' if in_rfe   else '—',
                    'Lasso': 'X' if in_lasso else '—',
                    'Methods': count,
                    'Decision': decision})

    summary_df = (pd.DataFrame(rows)
                .sort_values(['Methods', 'Feature'], ascending=[False, True]))

    print(summary_df.to_string(index=False))

    # Apply the decision: drop features that scored in fewer than 2 methods
    features_to_keep = [r['Feature'] for _, r in summary_df.iterrows() if (r['Decision'] == 'KEEP')]
    features_to_drop = [r['Feature'] for _, r in summary_df.iterrows() if r['Decision'] == 'REMOVE']

    print(f"Features kept   : {len(features_to_keep)}")
    print(f"Features dropped: {len(features_to_drop)}")
    print(f"\nDropped: {features_to_drop}")

    # Drop from both train and validation (use original column names, not dummies)
    cols_to_drop_train = [c for c in cols_keep if c in features_to_drop]

    df = df.drop(columns=cols_to_drop_train, errors='ignore')
    df_val   = df_val.drop(columns=cols_to_drop_train,   errors='ignore')

    print(f"\ndf shape after feature selection: {df.shape}")
    print(f"Retained features: {list(cols_keep)}")

    return df, df_val

