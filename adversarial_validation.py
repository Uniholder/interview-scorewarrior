import pandas as pd
import numpy as np
from typing import List, Optional, Tuple

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
from catboost import CatBoostClassifier, Pool

import matplotlib.pyplot as plt


def detect_categorical_columns(df: pd.DataFrame, user_cat_cols: Optional[List[str]] = None) -> List[str]:
    """Автоматически находит категориальные фичи (object/category/bool).
       Можно явно задать через user_cat_cols."""
    if user_cat_cols is not None:
        return list(user_cat_cols)
    cat_mask = (df.dtypes == "object") | (df.dtypes == "category") | (df.dtypes == "bool")
    return df.columns[cat_mask].tolist()


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """KS = max|FPR - TPR|."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return np.max(np.abs(tpr - fpr))


def adversarial_validation(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    cat_cols: Optional[List[str]] = None,
    n_splits: int = 5,
    random_state: int = 42,
    plot: bool = False,
    catboost_params: Optional[dict] = None,
) -> Tuple[pd.DataFrame, float, float]:
    """
    Возвращает:
      - DataFrame с важностями фич (усреднение по фолдам),
      - средний ROC-AUC по фолдам,
      - средний KS по фолдам.

    Интерпретация:
      AUC ~ 0.5 → распределения похожи (дрейф слабый),
      AUC > 0.6 → заметный дрейф/утечка/различия,
      AUC > 0.7 → сильные различия, проверьте топ-фичи.
    """
    # Проверки
    assert set(X_train.columns) == set(X_test.columns), "Train и Test должны иметь одинаковый набор колонок!"
    X_train = X_train.copy()
    X_test = X_test.copy()

    # Объединяем и ставим метку is_train
    X_train["is_train"] = 1
    X_test["is_train"] = 0
    df_all = pd.concat([X_train, X_test], axis=0, ignore_index=True)

    # Целевая метка для adv. validation
    y = df_all["is_train"].values.astype(int)
    df_all.drop(columns=["is_train"], inplace=True)

    # Определяем категор. признаки
    cat_cols = detect_categorical_columns(df_all, cat_cols)
    cat_idx = [df_all.columns.get_loc(c) for c in cat_cols]

    # Базовые параметры CatBoost
    if catboost_params is None:
        catboost_params = dict(
            loss_function="Logloss",
            eval_metric="AUC",
            iterations=5000,
            learning_rate=0.05,
            depth=8,
            l2_leaf_reg=6,
            random_strength=1.5,
            bootstrap_type="Bayesian",
            leaf_estimation_iterations=5,
            od_type="Iter",
            od_wait=200,
            verbose=False,
            random_seed=random_state,
        )

    # K-fold OOF
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_pred = np.zeros(df_all.shape[0], dtype=float)
    fold_aucs, fold_kss = [], []
    fold_importances = []

    # Лёгкий баланс классов (train/test могут быть неравны по размеру)
    class_weights = None
    pos = y.mean()
    if 0 < pos < 1:
        # вес для класса 0 и 1 обратно пропорционален их долям
        w0 = 0.5 / (1 - pos)
        w1 = 0.5 / pos
        class_weights = [w0, w1]

    for fold, (tr_idx, va_idx) in enumerate(skf.split(df_all, y), 1):
        X_tr, X_va = df_all.iloc[tr_idx], df_all.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        train_pool = Pool(X_tr, y_tr, cat_features=cat_idx)
        valid_pool = Pool(X_va, y_va, cat_features=cat_idx)

        model = CatBoostClassifier(**catboost_params)
        if class_weights is not None:
            model.set_params(class_weights=class_weights)

        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)

        # OOF предсказания
        pred = model.predict_proba(valid_pool)[:, 1]
        oof_pred[va_idx] = pred

        # Метрики
        auc = roc_auc_score(y_va, pred)
        ks = ks_statistic(y_va, pred)
        fold_aucs.append(auc)
        fold_kss.append(ks)

        # Важности (PredictionValuesChange на валидации стабильно работает)
        imp = model.get_feature_importance(valid_pool, type="PredictionValuesChange")
        fold_importances.append(pd.Series(imp, index=df_all.columns, name=f"fold_{fold}"))

        if plot:
            fpr, tpr, _ = roc_curve(y_va, pred)
            plt.figure()
            plt.plot(fpr, tpr, lw=2)
            plt.plot([0, 1], [0, 1], linestyle="--")
            plt.title(f"ROC (fold {fold}) AUC={auc:.3f}, KS={ks:.3f}")
            plt.xlabel("FPR")
            plt.ylabel("TPR")
            plt.show()

    # Итоги
    mean_auc = float(np.mean(fold_aucs))
    mean_ks = float(np.mean(fold_kss))

    imp_df = pd.concat(fold_importances, axis=1)
    imp_df["mean_importance"] = imp_df.mean(axis=1)
    imp_df["median_importance"] = imp_df.median(axis=1)
    imp_df["std_importance"] = imp_df.std(axis=1)
    imp_df["nonzero_folds"] = (imp_df.drop(columns=["mean_importance", "median_importance", "std_importance"]) > 0).sum(axis=1)
    imp_df = imp_df.sort_values("median_importance", ascending=False)

    if plot:
        # Топ-30 фич по медианной важности
        topn = 30 if imp_df.shape[0] > 30 else imp_df.shape[0]
        plt.figure(figsize=(8, max(6, topn * 0.25)))
        imp_df.head(topn)["median_importance"][::-1].plot(kind="barh")
        plt.title("Adversarial feature importance (median PredictionValuesChange)")
        plt.tight_layout()
        plt.show()

        # Гистограмма OOF-скорингов (ожидается разделимость при дрейфе)
        plt.figure()
        plt.hist(oof_pred[y == 1], bins=50, alpha=0.6, label="train", density=True)
        plt.hist(oof_pred[y == 0], bins=50, alpha=0.6, label="test", density=True)
        plt.legend()
        plt.title("OOF scores distribution (train vs test)")
        plt.xlabel("model score (P[is_train=1])")
        plt.ylabel("density")
        plt.show()

    return imp_df, mean_auc, mean_ks