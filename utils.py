import pandas as pd
import numpy as np
from functools import reduce


def calculate_avg_time_between_events(df):
    """
    Calculates the average time difference between consecutive events for each user.

    Args:
        df (pd.DataFrame): DataFrame with 'user_id' and 'event_ts' columns.

    Returns:
        pd.Series: A Series with user_id as index and the average time difference
                   as values.
    """
    # Sort events by user and timestamp
    df_sorted = df.sort_values(['user_id', 'event_ts'])

    # Calculate the time difference between consecutive events for each user
    df_sorted['time_diff'] = df_sorted.groupby('user_id')['event_ts'].diff()

    # Calculate the mean time difference for each user, excluding the first event (NaN diff)
    avg_time_diff = df_sorted.groupby('user_id')['time_diff'].mean()

    return avg_time_diff

def create_features(events_df, users_df):
    """
    Creates features
    """
    # Time between registration and event
    events_df['event_day'] = (events_df.event_ts - events_df.reg_ts).dt.days
    events_df['hours_till_event'] = (events_df.event_ts - events_df.reg_ts) / pd.Timedelta(hours=1)
    events_df['days_active'] = events_df.groupby(['user_id']).event_day.transform(lambda x: x.nunique())

    # Days active
    days_active = events_df.groupby(['user_id']).event_day.agg(days_active=lambda x: x.nunique())

    # Login event
    sessions_df = events_df[events_df.event_name == 'login']
    print('Logins count: ', sessions_df.shape[0])
    sessions_features = sessions_df.groupby(['user_id']).agg(
        sessions_count=('event_name', 'count'),
        sessions_len_max=('event_value', 'max'),
        sessions_len_mean=('event_value', 'mean'),
        sessions_len_median=('event_value', 'median'),
        # first_login=('event_ts', 'min'),
        # last_login=('event_ts', 'max'),
        hours_till_first_login=('hours_till_event', 'min')
    )
    # Calculate the average time between logins for each user in sessions_train
    avg_time_between_logins = calculate_avg_time_between_events(sessions_df)

    # Level up event
    level_df = events_df[events_df.event_name == 'level_up']
    print('Levelups count: ', level_df.shape[0])
    level_features = level_df.groupby(['user_id']).agg(
        level_max=('event_value', 'max'),
        hours_till_first_level_up=('hours_till_event', 'min'),
        days_active=('days_active', 'first')
    ).assign(
        levelup_rate=lambda df_x: df_x['level_max'] / df_x['days_active']
    ).drop(columns=['days_active'])

    # Finish quest event
    quests_df = events_df[events_df.event_name == 'finish_quest']
    print('Quests finished count: ', quests_df.shape[0])
    quests_features = quests_df.groupby(['user_id']).agg(
        quests_completed=('event_name', 'count'),
        quest_points_sum=('event_value', 'sum'),
        quest_points_mean=('event_value', 'mean'), # proxy for mean quest complexity
        quest_points_max=('event_value', 'max'), # max quest comlexity
        hours_till_first_quest_completed=('hours_till_event', 'min'),
        days_active=('days_active', 'first')
    ).assign(
        quests_completeion_rate=lambda df_x: df_x['quests_completed'] / df_x['days_active']
    ).drop(columns=['days_active'])

    # Battle events
    battles_df = events_df[events_df.event_name == 'battle']
    print('Battles events count: ', battles_df.shape[0])
    battles_features = battles_df.groupby(['user_id']).agg(
        battles_count=('event_name', 'count'),
        wins_count=('event_value', 'sum'),
        win_rate=('event_value', 'mean')
    )
    # win_rate_dynamics = battles_df.groupby(['user_id', 'event_day']).agg(
    #     win_rate=('event_value', 'mean')
    # ).pivot_table(index='user_id', columns='event_day')

    # Wealth on login
    wealth_df = events_df[events_df.event_name == 'wealth_on_login']
    print('Wealth on login count: ', wealth_df.shape[0])
    print('Wealth min: ', wealth_df.event_value.min())
    print('Wealth max: ', wealth_df.event_value.max())
    wealth_features = wealth_df.groupby(['user_id']).agg(
        wealth_max=('event_value', 'max'),
        wealth_min=('event_value', 'min'),
        wealth_change=('event_value', lambda x: x.max()/x.min())
    )
    wealth_dynamics = wealth_df.groupby(['user_id', 'event_day']).agg(
        # wealth_maxs=('event_value', 'max'),
        wealth_dynamics=('event_value', lambda x: x.max()/x.min())
    ).groupby('user_id').wealth_dynamics.agg(
        wealth_daily_gain_mean='mean',
        wealth_daily_gain_std='std',
        wealth_daily_gain_max='max'
    )

    # Payments
    payment_df = events_df[events_df.event_name == 'payment']
    print('Payments count: ', payment_df.shape[0])
    payment_features = payment_df.groupby(['user_id']).agg(
        payments_sum=('event_value', 'sum'),
        payments_count=('event_value', 'count'),
        hours_till_first_payment=('hours_till_event', 'min')
    )

    # Merge features
    features = [
        users_df,
        days_active,
        sessions_features,
        avg_time_between_logins,
        level_features,
        quests_features,
        battles_features,
        wealth_features,
        wealth_dynamics,
        payment_features
    ]

    result = reduce(lambda left, right: pd.merge(left, right, on='user_id', how='left'), features)
    print('Result shape: ', result.shape)

    return result

def preprocess_datasets(events: pd.DataFrame, users: pd.DataFrame):
    # cast the dates
    users.reg_ts = pd.to_datetime(users.reg_ts, unit='s')
    events.event_ts = pd.to_datetime(events.event_ts, unit='s')

    # !!! HARD CODE!!!
    users.fillna('US', inplace=True)


def correlation_feature_selection(df: pd.DataFrame, threshold: float = 0.98):
    corr_matrix = df.corr().abs()
    # Upper trianle mask
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]

    return to_drop


def smape(y_true, y_pred, eps=1e-12):
    # SMAPE в %, корректно работает при нулях
    num = 2.0 * np.abs(y_pred - y_true)
    den = np.abs(y_true) + np.abs(y_pred) + eps
    return 100.0 * np.mean(num / den)

def mape_safe(y_true, y_pred, eps=1e-12):
    # MAPE только по y_true > 0; возвращает (mape_%, доля_учтённых_объектов)
    mask = y_true > 0
    if mask.sum() == 0:
        return np.nan, 0.0
    m = 100.0 * np.mean(np.abs((y_true[mask] - y_pred[mask]) / (y_true[mask] + eps)))
    return m, mask.mean()

def rmsle_from_logs_rmse(rmse_log):
    # интерпретация RMSE в лог-шкале как средний мультипликативный разброс
    # ~ e^(rmse_log) - 1 (приближённая "типичная" относительная ошибка)
    return np.expm1(rmse_log)

def capture_curve(y_true, y_score, fractions=np.linspace(0.01, 1.0, 100)):
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    cumy = np.cumsum(y_sorted)
    total = cumy[-1] + 1e-12
    n = len(y_sorted)
    xs = np.asarray(fractions, float)
    ks = np.maximum(1, np.rint(xs * n).astype(int))
    ys = cumy[ks - 1] / total
    return xs, ys

def metrics_block(y_true, y_pred):
    rmse = root_mean_squared_error(y_true, y_pred)
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    smap = smape(y_true, y_pred)
    return rmse, mae, r2, smap

# def linear_calibration(y_true, y_pred):
#     mask = np.isfinite(y_true) & np.isfinite(y_pred)
#     lin = LinearRegression()
#     lin.fit(y_pred[mask].reshape(-1,1), y_true[mask])
#     a = float(lin.coef_[0]); b = float(lin.intercept_)
#     y_pred_cal = a * y_pred + b
#     return a, b, y_pred_cal

def make_calibration_table(y, y_pred, Q=20):
    df = pd.DataFrame({"y": y, "y_pred": y_pred})
    df["pred_bin"] = pd.qcut(df["y_pred"], q=Q, duplicates="drop")
    calib = (df.groupby("pred_bin", observed=True)
               .agg(y_mean=("y","mean"),
                    y_pred_mean=("y_pred","mean"),
                    count=("y","size"))
               .reset_index())
    calib["bias"] = calib["y_mean"] - calib["y_pred_mean"]
    calib["abs_bias"] = calib["bias"].abs()
    return calib