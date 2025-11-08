import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
from sklearn.model_selection import KFold
from catboost import CatBoostRegressor, Pool

def infer_cat_features(X: pd.DataFrame):
    """Returns indexes of cat cols"""
    cat_idx = []
    for i, c in enumerate(X.columns):
        if pd.api.types.is_object_dtype(X[c]) or pd.api.types.is_categorical_dtype(X[c]):
            cat_idx.append(i)
    return cat_idx

def optimize_catboost(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_trials: int = 100,
    n_splits: int = 5,
    seed: int = 42,
    use_log_target: bool = True,   # лог-таргет по умолчанию (для LTV это обычно лучше)
    cat_features: list[int] | None = None,
    use_gpu: bool = False,
    max_fit_iterations: int = 5000,   # потолок итераций; реальное число выберет early stopping
    early_stopping_rounds: int = 200,
):
    """Запускает Optuna-поиск гиперпараметров CatBoost с k-fold CV. Возвращает (study, best_params)."""

    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, (pd.Series, np.ndarray))

    # CatBoost дружит с NaN — ничего специально не заполняем.
    X_work = X.copy()

    # Катфичи: если не передали — попробуем определить автоматически.
    if cat_features is None:
        cat_features = infer_cat_features(X_work)

    # Лог-преобразование таргета (стабильнее для «длинных хвостов»).
    y_work = np.log1p(y) if use_log_target else y.copy()
    loss_metric = "RMSE"  # оптимизируем RMSE в выбранном пространстве (лог/линейное)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    # ---- Optuna objective ----
    def objective(trial: optuna.Trial):
        # Поисковое пространство (сдержанное и практичное)
        params = {
            "loss_function": loss_metric,
            "eval_metric": loss_metric,
            "iterations": max_fit_iterations,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "depth": trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-2, 1e3, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 200),
            "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
            "rsm": trial.suggest_float("rsm", 0.4, 1.0),  # colsample_bylevel
            "leaf_estimation_method": trial.suggest_categorical("leaf_estimation_method", ["Newton", "Gradient"]),
            "leaf_estimation_iterations": trial.suggest_int("leaf_estimation_iterations", 1, 10),
            "boosting_type": trial.suggest_categorical("boosting_type", ["Plain", "Ordered"]),
            "bootstrap_type": trial.suggest_categorical("bootstrap_type", ["Bayesian", "Bernoulli", "MVS"]),
            "border_count": trial.suggest_int("border_count", 32, 254),
            "one_hot_max_size": trial.suggest_int("one_hot_max_size", 2, 20),
            "random_seed": seed,
            "verbose": False,
            "allow_writing_files": False,
            "task_type": "GPU" if use_gpu else "CPU",
            "thread_count": -1,
        }

        # Условные гиперы
        if params["bootstrap_type"] == "Bayesian":
            params["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0.0, 10.0)
        else:  # для Bernoulli и MVS используется subsample
            params["subsample"] = trial.suggest_float("subsample", 0.5, 1.0)

        fold_scores = []
        # CV вручную, чтобы возвращать осмысленную среднюю метрику
        for tr_idx, va_idx in kf.split(X_work):
            X_tr, X_va = X_work.iloc[tr_idx], X_work.iloc[va_idx]
            y_tr, y_va = y_work.iloc[tr_idx], y_work.iloc[va_idx]

            train_pool = Pool(X_tr, y_tr, cat_features=cat_features)
            valid_pool = Pool(X_va, y_va, cat_features=cat_features)

            model = CatBoostRegressor(**params)
            model.fit(
                train_pool,
                eval_set=valid_pool,
                use_best_model=True,
                early_stopping_rounds=early_stopping_rounds,
            )

            # Берём лучшую валидационную метрику с этого фолда
            best_score = model.get_best_score()["validation"][loss_metric]
            fold_scores.append(best_score)

            # Доп. эвристика для ускорения: прерываем, если очевидно плохо
            trial.report(np.mean(fold_scores), step=len(fold_scores))
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_scores))

    # ---- Запуск Optuna ----
    study = optuna.create_study(
        study_name="catboost_ltv_opt",
        direction="minimize",  # минимизируем RMSE
        sampler=TPESampler(seed=seed, n_startup_trials=20),
        pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=0),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params.copy()
    # Восстановим обязательные/фиксированные поля для последующего обучения «как в trial»
    best_params.update({
        "loss_function": loss_metric,
        "eval_metric": loss_metric,
        "iterations": max_fit_iterations,
        "early_stopping_rounds": early_stopping_rounds,
        "random_seed": seed,
        "verbose": False,
        "allow_writing_files": False,
        "task_type": "GPU" if use_gpu else "CPU",
        "thread_count": -1,
    })

    return study, best_params