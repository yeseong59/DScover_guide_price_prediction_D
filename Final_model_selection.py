# =========================================================
# Korean Agricultural Price Forecasting
# FULL COPY-PASTE VERSION
# FIXED: submission shape handling
# =========================================================

# !pip -q install lightgbm xgboost

import os
import re
import glob
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

# =========================================================
# 1. PATHS
# =========================================================
TRAIN_PATH = '/content/drive/MyDrive/guide_11_colab/Dscover_Final_data_Fixed.csv'
TEST_DIR   = '/content/drive/MyDrive/guide_11_colab/test'
SUB_PATH   = '/content/drive/MyDrive/guide_11_colab/sample_submission.csv'
SAVE_PATH  = '/content/drive/MyDrive/guide_11_colab/submission_best_model_fixed_v3.csv'

# =========================================================
# 2. CONFIG
# =========================================================
TARGET_ITEMS = {
    '건고추': {'품종': ['화건'],          '단위': '30 kg',      '등급': '상품'},
    '감자':   {'품종': ['감자 수미'],      '단위': '20키로상자', '등급': '상'},
    '배':     {'품종': ['신고'],          '단위': '10 개',      '등급': '상품'},
    '깐마늘(국산)': {'품종': ['깐마늘(국산)'], '단위': '20 kg',      '등급': '상품'},
    '무':     {'품종': ['무'],            '단위': '20키로상자', '등급': '상'},
    '상추':   {'품종': ['청'],            '단위': '100 g',      '등급': '상품'},
    '배추':   {'품종': ['배추'],          '단위': '10키로망대', '등급': '상'},
    '양파':   {'품종': ['양파'],          '단위': '1키로',      '등급': '상'},
    '대파':   {'품종': ['대파(일반)'],     '단위': '1키로단',    '등급': '상'},
    '사과':   {'품종': ['홍로', '후지'],   '단위': '10 개',      '등급': '상품'},
}

ITEM_ORDER = list(TARGET_ITEMS.keys())
HORIZONS = [1, 2, 3]
VALID_YEAR = 2021

ITEM_CLIP = {
    "건고추": (0.50, 1.70),
    "사과": (0.60, 1.50),
    "감자": (0.70, 1.35),
    "배": (0.80, 1.20),
    "깐마늘(국산)": (0.80, 1.20),
    "무": (0.70, 1.35),
    "상추": (0.60, 1.50),
    "배추": (0.60, 1.50),
    "양파": (0.75, 1.30),
    "대파": (0.65, 1.40),
}

VOLATILE_ITEMS = {"건고추", "상추", "배추"}

# =========================================================
# 3. METRIC
# =========================================================
def nmae(y_true, y_pred, eps=1e-8):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.mean(np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), eps))

# =========================================================
# 4. DATE / TIME HELPERS
# =========================================================
def step_to_day(x):
    x = str(x).strip()
    if ('상' in x) or (x == '1') or (x == '1순'):
        return 5
    elif ('중' in x) or (x == '2') or (x == '2순'):
        return 15
    else:
        return 25

def add_train_date(df):
    df = df.copy()
    df['date'] = pd.to_datetime({
        'year': df['연도'].astype(int),
        'month': df['월'].astype(int),
        'day': df['순'].apply(step_to_day).astype(int)
    })
    return df

def parse_relative_time(s):
    s = str(s).strip()

    if re.fullmatch(r'T순|T', s):
        return 0

    m = re.search(r'T-(\d+)', s)
    if m:
        return -int(m.group(1))

    m = re.search(r'T\+(\d+)', s)
    if m:
        return int(m.group(1))

    m = re.search(r'(\d+)', s)
    if m:
        return int(m.group(1))

    raise ValueError(f"Cannot parse relative time from: {s}")

def add_test_time_idx(df):
    df = df.copy()
    df['time_idx'] = df['시점'].apply(parse_relative_time)
    return df

def extract_test_num_from_path(path):
    base = os.path.basename(path)
    m = re.search(r'TEST_(\d+)\.csv', base)
    return int(m.group(1)) if m else 999999

# =========================================================
# 5. FILTERING / SERIES BUILDING
# =========================================================
def filter_item_rows(df, item):
    cfg = TARGET_ITEMS[item]
    out = df[
        (df['품목명'].astype(str).str.strip() == item) &
        (df['품종명'].astype(str).str.strip().isin(cfg['품종'])) &
        (df['거래단위'].astype(str).str.strip() == cfg['단위']) &
        (df['등급'].astype(str).str.strip() == cfg['등급'])
    ].copy()
    return out

def build_train_series(raw_train, item):
    df = filter_item_rows(raw_train, item)

    g = df.groupby(['date', '연도'], as_index=False)[['평균가격(원)', '평년 평균가격(원)']].mean()
    g = g.sort_values('date').reset_index(drop=True)
    g['item'] = item

    for c in ['평균가격(원)', '평년 평균가격(원)']:
        g[c] = g[c].replace(0, np.nan).ffill().bfill()

    return g

def build_test_series(test_df, item):
    df = filter_item_rows(test_df, item)

    g = df.groupby(['time_idx'], as_index=False)[['평균가격(원)', '평년 평균가격(원)']].mean()
    g = g.sort_values('time_idx').reset_index(drop=True)
    g['item'] = item

    for c in ['평균가격(원)', '평년 평균가격(원)']:
        g[c] = g[c].replace(0, np.nan).ffill().bfill()

    return g

# =========================================================
# 6. FEATURE ENGINEERING
# =========================================================
def make_common_features(df, time_col):
    df = df.copy().sort_values(time_col).reset_index(drop=True)

    price = df['평균가격(원)']
    clim  = df['평년 평균가격(원)']

    for lag in [1, 2, 3, 4, 5, 6, 9]:
        df[f'lag_{lag}'] = price.shift(lag)

    for w in [2, 3, 6]:
        df[f'roll_mean_{w}'] = price.shift(1).rolling(w).mean()
        df[f'roll_std_{w}']  = price.shift(1).rolling(w).std().fillna(0)

    df['diff_1'] = price.shift(1) - price.shift(2)
    df['diff_3'] = price.shift(1) - price.shift(4)
    df['pct_change_1'] = price.shift(1) / (price.shift(2) + 1e-6) - 1
    df['pct_change_3'] = price.shift(1) / (price.shift(4) + 1e-6) - 1
    df['momentum_3'] = price.shift(1) / (price.shift(3) + 1e-6)
    df['momentum_6'] = price.shift(1) / (price.shift(6) + 1e-6)

    df['clim_current'] = clim
    for lag in [1, 3, 6]:
        df[f'clim_lag_{lag}'] = clim.shift(lag)
    for w in [3, 6]:
        df[f'clim_roll_mean_{w}'] = clim.shift(1).rolling(w).mean()

    df['price_gap'] = price.shift(1) - clim.shift(1)
    df['price_ratio'] = price.shift(1) / (clim.shift(1) + 1e-6)
    df['price_to_roll3'] = price.shift(1) / (df['roll_mean_3'] + 1e-6)
    df['gap_to_roll3'] = (price.shift(1) - df['roll_mean_3']) / (df['roll_mean_3'] + 1e-6)
    df['volatility_ratio_3'] = df['roll_std_3'] / (df['roll_mean_3'] + 1e-6)
    df['volatility_ratio_6'] = df['roll_std_6'] / (df['roll_mean_6'] + 1e-6)

    return df

def make_supervised(df_feat, horizon):
    df = df_feat.copy()
    df['target'] = df['평균가격(원)'].shift(-horizon)
    return df

# =========================================================
# 7. MODELS
# =========================================================
def get_models():
    return {
        'lgbm': LGBMRegressor(
            n_estimators=350,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.05,
            reg_lambda=0.20,
            min_child_samples=10,
            random_state=42
        ),
        'xgb': XGBRegressor(
            n_estimators=350,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.05,
            reg_lambda=0.20,
            min_child_weight=2,
            objective='reg:squarederror',
            random_state=42
        ),
        'ridge': Ridge(alpha=1.0)
    }

# =========================================================
# 8. CLIPPING
# =========================================================
def clip_prediction(item, pred, last_price, roll_mean_3, roll_std_3):
    pred = float(pred)
    last_price = float(last_price) if pd.notna(last_price) else pred
    roll_mean_3 = float(roll_mean_3) if pd.notna(roll_mean_3) else last_price
    roll_std_3 = float(roll_std_3) if pd.notna(roll_std_3) else 0.0

    low_ratio, high_ratio = ITEM_CLIP[item]
    vol = roll_std_3 / max(abs(roll_mean_3), 1e-6)

    low = last_price * max(low_ratio, 1 - 1.5 * vol)
    high = last_price * min(high_ratio, 1 + 1.5 * vol)

    if low > high:
        low, high = min(low, high), max(low, high)

    return float(np.clip(pred, low, high))

# =========================================================
# 9. TRAIN BEST MODEL PER ITEM x HORIZON
# =========================================================
def train_best_per_item_horizon(train_series, item):
    feat = make_common_features(train_series, time_col='date')
    trained = {}

    for h in HORIZONS:
        df_sup = make_supervised(feat, h).copy()

        feature_drop = ['date', '연도', 'item', '평균가격(원)', 'target']
        feature_cols = [c for c in df_sup.columns if c not in feature_drop]

        df_sup = df_sup.dropna(subset=['target']).copy()
        df_sup[feature_cols] = df_sup[feature_cols].replace([np.inf, -np.inf], np.nan)

        train_df = df_sup[df_sup['연도'] < VALID_YEAR].copy()
        valid_df = df_sup[df_sup['연도'] == VALID_YEAR].copy()

        X_train = train_df[feature_cols].copy().ffill().bfill().fillna(0)
        X_valid = valid_df[feature_cols].copy().ffill().bfill().fillna(0)
        y_train = train_df['target'].copy()
        y_valid = valid_df['target'].copy()

        use_log = item in VOLATILE_ITEMS
        y_train_fit = np.log1p(np.maximum(y_train, 0)) if use_log else y_train.values

        best_name = None
        best_model = None
        best_score = np.inf

        if len(X_train) < 20 or len(X_valid) == 0:
            trained[h] = {
                'best_model_name': 'naive_last',
                'best_model': None,
                'feature_cols': feature_cols,
                'use_log': False,
                'valid_score': None
            }
            continue

        for model_name, model in get_models().items():
            try:
                model.fit(X_train, y_train_fit)
                pred = model.predict(X_valid)
                if use_log:
                    pred = np.expm1(pred)
                pred = np.maximum(pred, 0)
                score = nmae(y_valid.values, pred)

                if score < best_score:
                    best_score = score
                    best_name = model_name
                    best_model = model
            except Exception as e:
                print(f"[ERROR] item={item}, h={h}, model={model_name}: {e}")

        if best_name is None:
            trained[h] = {
                'best_model_name': 'naive_last',
                'best_model': None,
                'feature_cols': feature_cols,
                'use_log': False,
                'valid_score': None
            }
            continue

        full_df = df_sup[df_sup['연도'] <= VALID_YEAR].copy()
        X_full = full_df[feature_cols].copy().replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0)
        y_full = full_df['target'].copy()
        y_full_fit = np.log1p(np.maximum(y_full, 0)) if use_log else y_full.values

        final_model = get_models()[best_name]
        final_model.fit(X_full, y_full_fit)

        trained[h] = {
            'best_model_name': best_name,
            'best_model': final_model,
            'feature_cols': feature_cols,
            'use_log': use_log,
            'valid_score': best_score
        }

    return trained

# =========================================================
# 10. RECURSIVE TEST PREDICTION
# =========================================================
def append_future_test_row(hist_df, pred_price):
    hist_df = hist_df.copy().sort_values('time_idx').reset_index(drop=True)
    last = hist_df.iloc[-1].copy()

    new_row = last.copy()
    new_row['time_idx'] = int(last['time_idx']) + 1
    new_row['평균가격(원)'] = float(max(pred_price, 0))
    new_row['평년 평균가격(원)'] = float(last['평년 평균가격(원)']) if pd.notna(last['평년 평균가격(원)']) else float(last['평균가격(원)'])

    return pd.concat([hist_df, pd.DataFrame([new_row])], ignore_index=True)

def predict_3steps_for_item(test_series, item, trained_info):
    preds = []
    working = test_series.copy().sort_values('time_idx').reset_index(drop=True)

    for h in HORIZONS:
        feat = make_common_features(working, time_col='time_idx')
        last_row = feat.iloc[[-1]].copy()

        info = trained_info[h]
        model_name = info['best_model_name']
        model = info['best_model']
        feature_cols = info['feature_cols']
        use_log = info['use_log']

        X_last = last_row[feature_cols].copy().replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0)

        if model_name == 'naive_last' or model is None:
            raw_pred = float(last_row['lag_1'].values[0])
        else:
            raw_pred = float(model.predict(X_last)[0])
            if use_log:
                raw_pred = float(np.expm1(raw_pred))

        raw_pred = max(raw_pred, 0)

        clipped = clip_prediction(
            item=item,
            pred=raw_pred,
            last_price=last_row['lag_1'].values[0] if 'lag_1' in last_row.columns else working['평균가격(원)'].iloc[-1],
            roll_mean_3=last_row['roll_mean_3'].values[0] if 'roll_mean_3' in last_row.columns else working['평균가격(원)'].tail(3).mean(),
            roll_std_3=last_row['roll_std_3'].values[0] if 'roll_std_3' in last_row.columns else working['평균가격(원)'].tail(3).std(),
        )

        preds.append(clipped)
        working = append_future_test_row(working, clipped)

    return preds

# =========================================================
# 11. FLEXIBLE SUBMISSION CREATION
# =========================================================
def build_submission(sample_sub, test_files, all_pred_dicts):
    """
    Supports:
    A) rows = test_files, cols = 30 prediction columns
    B) rows = test_files * 3 horizons, cols = 10 item columns  <-- likely your case
    """
    sub = sample_sub.copy()
    id_col = sub.columns[0]
    pred_cols = list(sub.columns[1:])

    # test id mapping
    ordered_test_info = sorted(
        [(extract_test_num_from_path(p), os.path.basename(p).replace('.csv', '')) for p in test_files],
        key=lambda x: x[0]
    )
    ordered_test_ids = [x[1] for x in ordered_test_info]

    # CASE A: one row per test file, 30 pred cols
    if len(sub) == len(test_files) and len(pred_cols) == len(ITEM_ORDER) * 3:
        print("[INFO] submission format detected: one row per test file, 30 prediction columns")
        for i, test_id in enumerate(ordered_test_ids):
            row_vals = []
            for item in ITEM_ORDER:
                row_vals.extend(all_pred_dicts[i][item])   # [h1,h2,h3]
            sub.loc[i, pred_cols] = row_vals
        return sub

    # CASE B: one row per (test file, horizon), 10 item cols
    if len(sub) == len(test_files) * 3 and len(pred_cols) == len(ITEM_ORDER):
        print("[INFO] submission format detected: one row per (test file, horizon), 10 item columns")

        # Try to use first column values like TEST_00+1순
        for i, row_id in enumerate(sub[id_col].astype(str)):
            m_test = re.search(r'(TEST_\d+)', row_id)
            m_h = re.search(r'\+?([123])순', row_id)

            if m_test and m_h:
                test_id = m_test.group(1)
                h = int(m_h.group(1))
                if test_id in ordered_test_ids:
                    test_idx = ordered_test_ids.index(test_id)
                    for item in ITEM_ORDER:
                        if item in pred_cols:
                            sub.loc[i, item] = all_pred_dicts[test_idx][item][h-1]
            else:
                # fallback by row order: every 3 rows belong to one test file
                test_idx = i // 3
                h = (i % 3) + 1
                for item in ITEM_ORDER:
                    if item in pred_cols:
                        sub.loc[i, item] = all_pred_dicts[test_idx][item][h-1]

        return sub

    raise ValueError(
        f"Unsupported sample_submission shape: rows={len(sub)}, pred_cols={len(pred_cols)}. "
        f"Need either ({len(test_files)}, 30) or ({len(test_files)*3}, 10) prediction structure."
    )

# =========================================================
# 12. MAIN
# =========================================================
def main():
    print("Loading train...")
    train_raw = pd.read_csv(TRAIN_PATH)
    train_raw = add_train_date(train_raw)

    print("Training per item x horizon...")
    trained_models = {}
    train_logs = []

    for item in ITEM_ORDER:
        train_series = build_train_series(train_raw, item)
        print(f"[{item}] train rows = {len(train_series)}")

        trained = train_best_per_item_horizon(train_series, item)
        trained_models[item] = trained

        for h in HORIZONS:
            train_logs.append({
                'item': item,
                'horizon': h,
                'best_model': trained[h]['best_model_name'],
                'valid_score': trained[h]['valid_score']
            })

    train_log_df = pd.DataFrame(train_logs)
    print("\nValidation summary:")
    print(train_log_df)

    print("\nLoading test files...")
    test_files = sorted(glob.glob(os.path.join(TEST_DIR, 'TEST_*.csv')), key=extract_test_num_from_path)
    print(f"Found {len(test_files)} test files")

    all_pred_dicts = []
    selection_rows = []

    for path in test_files:
        test_df = pd.read_csv(path)
        test_df = add_test_time_idx(test_df)

        pred_dict = {}
        for item in ITEM_ORDER:
            test_series = build_test_series(test_df, item)

            if len(test_series) < 3:
                pred_dict[item] = [0.0, 0.0, 0.0]
            else:
                pred_dict[item] = predict_3steps_for_item(
                    test_series=test_series,
                    item=item,
                    trained_info=trained_models[item]
                )

            selection_rows.append({
                'test_file': os.path.basename(path),
                'item': item,
                'h1_model': trained_models[item][1]['best_model_name'],
                'h2_model': trained_models[item][2]['best_model_name'],
                'h3_model': trained_models[item][3]['best_model_name'],
                'pred_h1': pred_dict[item][0],
                'pred_h2': pred_dict[item][1],
                'pred_h3': pred_dict[item][2],
            })

        all_pred_dicts.append(pred_dict)

    sample_sub = pd.read_csv(SUB_PATH)
    submission = build_submission(sample_sub, test_files, all_pred_dicts)
    submission.to_csv(SAVE_PATH, index=False, encoding='utf-8-sig')

    selection_log_df = pd.DataFrame(selection_rows)

    print(f"\nSaved submission to: {SAVE_PATH}")
    print("\nSubmission preview:")
    print(submission.head())

    print("\nSelection log preview:")
    print(selection_log_df.head())

    return submission, train_log_df, selection_log_df

submission_df, train_log_df, selection_log_df = main()
