"""Turn a table into what a model needs: X (the inputs) and y (the target)."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.compose import make_column_transformer
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, GroupKFold
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score, confusion_matrix, ConfusionMatrixDisplay
)

from src.config import SEED

def scale_columns(df: pd.DataFrame, cols: list = None, scaler: MinMaxScaler = None):
    """Scale selected columns with MinMaxScaler.
    Returns (scaled_df, fitted_scaler). Pass a fitted scaler to reuse it on test data."""
    df = df.copy()
    if cols is None:
        cols = df.columns.tolist()
    if scaler is None:
        scaler = MinMaxScaler()
        df[cols] = scaler.fit_transform(df[cols])
    else:
        df[cols] = scaler.transform(df[cols])
    return df

def build_pipeline_decision_tree(num_cols, cat_cols):

    preprocessor = make_column_transformer(
        ("passthrough", num_cols),
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        remainder="drop",  # patient_nbr and anything not listed is dropped
    )
    return make_pipeline(
        preprocessor,
        DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
    )


def build_pipeline_random_forest(num_cols, cat_cols, **model_params):
    """Build a preprocessing and Random Forest pipeline ready to fit.

    Numeric columns pass through unchanged; categorical columns are one-hot
    encoded with unseen categories ignored at prediction time. Any keyword
    arguments in ``model_params`` are passed to ``RandomForestClassifier``.
    Defaults make results reproducible and account for the imbalanced target.
    """
    preprocessor = make_column_transformer(
        ("passthrough", num_cols),
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        remainder="drop",  # Unlisted columns (such as patient_nbr) are excluded.
    )
    model_params.setdefault("random_state", SEED)
    model_params.setdefault("class_weight", "balanced")
    return make_pipeline(
        preprocessor,
        RandomForestClassifier(**model_params),
    )


def build_pipeline_hist_gradient_boosting(num_cols, cat_cols, **model_params):
    """Build an ordinal-encoding and HistGradientBoosting pipeline ready to fit.

    Categorical columns come first, as ordinal codes the model treats as native
    categories (unseen categories become missing). Numeric columns pass through.
    ``model_params`` are passed to ``HistGradientBoostingClassifier``.
    """
    preprocessor = make_column_transformer(
        (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), cat_cols),
        ("passthrough", num_cols),
        remainder="drop",  # Unlisted columns (such as patient_nbr) are excluded.
    )
    model_params.setdefault("categorical_features", list(range(len(cat_cols))))
    model_params.setdefault("early_stopping", False)
    model_params.setdefault("random_state", SEED)
    return make_pipeline(
        preprocessor,
        HistGradientBoostingClassifier(**model_params),
    )


def tune_decision_tree(
    pipe,
    X_train,
    y_train,
    groups,
    param_grid,
    param_dist,
    method="random",
    scoring="average_precision",
    n_iter=50,
    n_splits=5,
):
    cv = GroupKFold(n_splits=n_splits)

    if method == "grid":
        search = GridSearchCV(
            pipe,
            param_grid,
            scoring=scoring,
            cv=cv,
            n_jobs=-1,
            verbose=1,
            refit=True,
        )
    elif method == "random":
        search = RandomizedSearchCV(
            pipe,
            param_dist,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv,
            n_jobs=-1,
            verbose=1,
            random_state=SEED,
            refit=True,
        )
    else:
        raise ValueError("method must be 'grid' or 'random'")

    search.fit(X_train, y_train, groups=groups)

    print(f"\nBest CV {scoring}: {search.best_score_:.4f}")
    print("Best params:")
    for k, v in search.best_params_.items():
        print(f"  {k}: {v}")
    return search


def tune_random_forest(
    pipe,
    X_train,
    y_train,
    groups,
    param_dist=None,
    scoring="average_precision",
    n_iter=20,
    n_splits=5,
):
    """Tune and fit a Random Forest pipeline with grouped cross-validation.

    ``param_dist`` keys should use the pipeline step name, for example
    ``randomforestclassifier__max_depth``. If omitted, a small default search
    is used. Returns the fitted ``RandomizedSearchCV``; its ``best_estimator_``
    is the refitted pipeline and can be used to predict.
    """
    if param_dist is None:
        param_dist = {
            "randomforestclassifier__n_estimators": [100, 200, 300],
            "randomforestclassifier__max_depth": [None, 10, 20],
            "randomforestclassifier__min_samples_leaf": [1, 2, 5],
            "randomforestclassifier__max_features": ["sqrt", 0.5],
        }

    cv = GroupKFold(n_splits=n_splits)
    search = RandomizedSearchCV(
        pipe,
        param_dist,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        verbose=1,
        random_state=SEED,
        refit=True,
    )
    search.fit(X_train, y_train, groups=groups)

    print(f"\nBest CV {scoring}: {search.best_score_:.4f}")
    print("Best params:")
    for key, value in search.best_params_.items():
        print(f"  {key}: {value}")
    return search

def evaluate(model, X, y, threshold=0.5, name="validation"):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)

    print(f"\n=== {name} (threshold={threshold}) ===")
    print(f"ROC-AUC:           {roc_auc_score(y, proba):.4f}")
    print(f"PR-AUC (avg prec): {average_precision_score(y, proba):.4f}")

    fig, ax = plt.subplots(figsize=(8, 4))
    ConfusionMatrixDisplay.from_predictions(
        y, pred,
        display_labels=["Not <30d", "Readmitted <30d"],
        cmap="Blues",
        values_format="d",
        ax=ax,
    )
    ax.set_title(f"Confusion matrix - validation (threshold={threshold})")
    plt.tight_layout()
    plt.show()

    conf_matrix = confusion_matrix(y, pred)
    # print(conf_matrix)
    class_report = classification_report(y, pred, digits=3)
    print(class_report)
    return proba, conf_matrix, class_report
