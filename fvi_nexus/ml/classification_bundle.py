"""
Supervised degradation heads: Random Forest + XGBoost with shared hold-out evaluation.

Trains on identical stratified splits for defensible RF vs XGBoost comparison (classification performance).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, label_binarize

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None  # type: ignore[misc, assignment]


@dataclass
class ClassifierEvalBundle:
    model: Any
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    roc_auc_ovr: float | None
    confusion_matrix: np.ndarray
    y_test: np.ndarray
    y_pred: np.ndarray
    y_proba: np.ndarray
    classes: np.ndarray


def _multiclass_roc_auc_ovr(y_true_str: np.ndarray, y_proba: np.ndarray, class_order: list) -> float | None:
    if len(class_order) < 2:
        return None
    y_bin = label_binarize(np.asarray(y_true_str), classes=class_order)
    if y_bin.shape[1] < 2:
        return None
    try:
        return float(roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr"))
    except ValueError:
        return None


def train_rf_and_xgb_eval(
    X: np.ndarray,
    y: np.ndarray,
    random_state: int = 42,
) -> tuple[ClassifierEvalBundle, ClassifierEvalBundle | None, LabelEncoder]:
    """
    Fit RF (required) and XGBoost (optional if package installed) on the same split.
    """
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    try:
        X_train, X_test, y_train, y_test, y_train_enc, y_test_enc = train_test_split(
            X, y, y_enc, test_size=0.25, random_state=random_state, stratify=y_enc
        )
    except ValueError:
        X_train, X_test, y_train, y_test, y_train_enc, y_test_enc = train_test_split(
            X, y, y_enc, test_size=0.25, random_state=random_state
        )

    classes = le.classes_

    rf = RandomForestClassifier(
        n_estimators=160,
        max_depth=14,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1,
    )
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    proba_rf = rf.predict_proba(X_test)

    rf_bundle = _bundle_from_preds(rf, y_test, y_pred_rf, proba_rf, le)

    xgb_bundle: ClassifierEvalBundle | None = None
    if XGBClassifier is not None:
        xgb = XGBClassifier(
            n_estimators=200,
            max_depth=7,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.2,
            random_state=random_state,
            n_jobs=1,
            objective="multi:softprob",
            eval_metric="mlogloss",
        )
        xgb.fit(X_train, y_train_enc)
        y_pred_xgb_enc = xgb.predict(X_test)
        y_pred_xgb = le.inverse_transform(y_pred_xgb_enc.astype(int))
        proba_xgb = xgb.predict_proba(X_test)
        xgb_bundle = _bundle_from_preds_xgb(xgb, y_test, y_pred_xgb, proba_xgb, le)

    return rf_bundle, xgb_bundle, le


def _bundle_from_preds(model, y_test, y_pred, y_proba, le: LabelEncoder) -> ClassifierEvalBundle:
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    class_order = list(model.classes_)
    roc = _multiclass_roc_auc_ovr(np.asarray(y_test), y_proba, class_order)
    cm = confusion_matrix(y_test, y_pred, labels=list(le.classes_))
    return ClassifierEvalBundle(
        model=model,
        accuracy=acc,
        precision_macro=prec,
        recall_macro=rec,
        f1_macro=f1,
        roc_auc_ovr=roc,
        confusion_matrix=np.asarray(cm, dtype=float),
        y_test=np.asarray(y_test),
        y_pred=np.asarray(y_pred),
        y_proba=np.asarray(y_proba, dtype=float),
        classes=np.asarray(le.classes_),
    )


def _bundle_from_preds_xgb(model, y_test, y_pred, y_proba, le: LabelEncoder) -> ClassifierEvalBundle:
    """XGBoost `classes_` are encoded ordinals; ROC uses encoded hold-out labels."""
    y_test = np.asarray(y_test)
    y_pred = np.asarray(y_pred)
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=list(le.classes_))
    y_e = le.transform(y_test)
    n_c = int(y_proba.shape[1])
    y_bin = label_binarize(y_e, classes=np.arange(n_c))
    try:
        roc = float(roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr"))
    except ValueError:
        roc = None
    return ClassifierEvalBundle(
        model=model,
        accuracy=acc,
        precision_macro=prec,
        recall_macro=rec,
        f1_macro=f1,
        roc_auc_ovr=roc,
        confusion_matrix=np.asarray(cm, dtype=float),
        y_test=y_test,
        y_pred=y_pred,
        y_proba=np.asarray(y_proba, dtype=float),
        classes=np.asarray(le.classes_),
    )
