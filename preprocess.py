import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PowerTransformer
import pickle

# === 경로 & 컬럼 설정 ===
RAW_DATA_DIR = Path("raw_data")
result_dir = "preprocessed_data/"

DATE_COL = "날짜"
OPEN_COL = "시가"
HIGH_COL = "고가"
LOW_COL = "저가"
CLOSE_COL = "종가"
VOLUME_COL = "거래량"

CHANGE_RATE_COL = "등락률"
BPS_COL = "BPS"
PER_COL = "PER"
PBR_COL = "PBR"
DIV_COL = "DIV"
DPS_COL = "DPS"
EPS_COL = "EPS"

INST_COL = "기관합계"
OTHER_CORP_COL = "기타법인"
INDIV_COL = "개인"
FOREIGN_COL = "외국인합계"
TOTAL_COL = "전체"

SHARES_OUT_COL = "상장주식수"
FOREIGN_HOLDING_COL = "보유수량"          # 외국인 보유수량
FOREIGN_OWNERSHIP_COL = "지분율"         # 외국인 지분율
FOREIGN_LIMIT_COL = "한도수량"           # 외국인 한도수량
FOREIGN_LIMIT_RATIO_COL = "한도소진률"   # 외국인 한도소진률

MIN_DATE = pd.Timestamp("2020-11-01")
MAX_DATE = pd.Timestamp("2025-12-19")

def preprocess_stock_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.reset_index()

    # 혹시 모를 공백 제거
    df.columns = df.columns.str.strip()

    # 날짜 파싱
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    
    df = df[(df[DATE_COL] >= MIN_DATE) & (df[DATE_COL] <= MAX_DATE)]

    # df[DATE_COL] 는 이미 datetime이라고 가정
    dt = df[DATE_COL]

    # 1) 각 달의 몇 번째 날(1~days_in_month) -> 달마다 주기가 달라서 days_in_month 사용
    day = dt.dt.day
    dim = dt.dt.days_in_month  # 각 행의 해당 달 일수(28~31)

    angle_day = 2 * np.pi * (day - 1) / dim
    df["day_in_month_sin"] = np.sin(angle_day)
    df["day_in_month_cos"] = np.cos(angle_day)

    # 2) 요일 (월=0 ~ 일=6) -> 7일 주기
    dow = dt.dt.dayofweek
    angle_dow = 2 * np.pi * dow / 7
    df["day_of_week_sin"] = np.sin(angle_dow)
    df["day_of_week_cos"] = np.cos(angle_dow)

    # 숫자형 변환(콤마/공백 제거 포함)
    def _to_num(s: pd.Series) -> pd.Series:
        return pd.to_numeric(
            s.astype(str).str.replace(",", "", regex=False).str.strip(),
            errors="coerce"
        )

    num_cols = [
        "시가","고가","저가","종가","거래량","등락률","BPS","PER","PBR","EPS","DIV","DPS",
        "기관합계","기타법인","개인","외국인합계",
        "상장주식수","보유수량","지분율","한도수량","한도소진률"
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = _to_num(df[c])

    # 1) 가격 관련 파생 피처
    prev_close = df[CLOSE_COL].shift(1)
    df["gap"] = (df[OPEN_COL] - prev_close) / (prev_close + 1.0)
    df["high_low_spread"] = (df[HIGH_COL] - df[LOW_COL]) / (df[CLOSE_COL] + 1.0)

    # 1) 거래량 = 거래량 * 시가
    if {"거래량", "시가"}.issubset(df.columns):
        df["거래량"] = df["거래량"] * df["시가"]
        df["vol_ma_5"] = df[VOLUME_COL].rolling(window=5, min_periods=3).mean()
        df["vol_ma_20"] = df[VOLUME_COL].rolling(window=20, min_periods=6).mean()
        df["vol_ma_60"] = df[VOLUME_COL].rolling(window=60, min_periods=20).mean()
        df["vol_ratio_5"] = (df[VOLUME_COL] / (df["vol_ma_5"] + 1.0) - 1) * 10
        df["vol_ratio_20"] = (df[VOLUME_COL] / (df["vol_ma_20"] + 1.0) - 1) * 10
        df["vol_ratio_60"] = (df[VOLUME_COL] / (df["vol_ma_60"] + 1.0) - 1) * 10
        df["vol_diff"] = (df[VOLUME_COL] / (df[VOLUME_COL].shift(1) + 1.0) - 1) * 10
        df["vol_diff_ma_5"] = df[VOLUME_COL].diff().rolling(window=5, min_periods=3).mean()
        df["vol_diff_ma_20"] = df[VOLUME_COL].diff().rolling(window=20, min_periods=6).mean()
        df["vol_diff_ma_60"] = df[VOLUME_COL].diff().rolling(window=60, min_periods=20).mean()

    # 2) 기관합계/기타법인/개인/외국인합계 = (해당값 / (상장주식수*시가)) * 10
    flow_cols = ["기관합계", "기타법인", "개인", "외국인합계"]
    if {"상장주식수", "시가"}.issubset(df.columns):
        denom = df["상장주식수"] * df["시가"]
        for c in flow_cols:
            if c in df.columns:
                df[c] = (df[c] / denom) * 10
                df[f"{c}_ma_5"] = df[c].rolling(window=5, min_periods=3).mean()
                df[f"{c}_ma_10"] = df[c].rolling(window=10, min_periods=3).mean()
                df[f"{c}_ma_20"] = df[c].rolling(window=20, min_periods=6).mean()
                df[f"{c}_ma_60"] = df[c].rolling(window=60, min_periods=20).mean()
                df[f"{c}_diff"] = (df[c] / (df[c].shift(1) + 1.0) - 1) * 10
                df[f"{c}_diff_ma_5"] = df[f"{c}_diff"].rolling(window=5, min_periods=3).mean()
                df[f"{c}_diff_ma_10"] = df[f"{c}_diff"].rolling(window=10, min_periods=3).mean()
                df[f"{c}_diff_ma_20"] = df[f"{c}_diff"].rolling(window=20, min_periods=6).mean()
                df[f"{c}_diff_ma_60"] = df[f"{c}_diff"].rolling(window=60, min_periods=20).mean()

    df = df.copy()

    # 4) 지분율/한도소진률 = / 10
    for c in ["지분율", "한도소진률"]:
        if c in df.columns:
            df[c] = df[c] / 10
    df["지분율변화율"] = (df["지분율"] / (df["지분율"].shift(1) + 1e-6) - 1) * 10
    df[f"지분율_ma_5"] = df["지분율"].rolling(window=5, min_periods=3).mean()
    df[f"지분율_ma_10"] = df["지분율"].rolling(window=10, min_periods=3).mean()
    df[f"지분율_ma_20"] = df["지분율"].rolling(window=20, min_periods=6).mean()
    df[f"지분율_ma_60"] = df["지분율"].rolling(window=60, min_periods=20).mean()
    df[f"지분율변화율_ma_5"] = df["지분율변화율"].rolling(window=5, min_periods=3).mean()
    df[f"지분율변화율_ma_10"] = df["지분율변화율"].rolling(window=10, min_periods=3).mean()
    df[f"지분율변화율_ma_20"] = df["지분율변화율"].rolling(window=20, min_periods=6).mean()
    df[f"지분율변화율_ma_60"] = df["지분율변화율"].rolling(window=60, min_periods=20).mean()

    # 5) 상장주식수/보유수량/한도수량 제거
    drop_cols = [c for c in ["전체", "상장주식수", "보유수량", "한도수량"] if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    # 6) 상장폐지된 종목 제거
    df = df[df["시가"] >= 1]

    # 7) PER 기반 이익수익률
    df["earnings_yield"] = 1.0 / (df[PER_COL] + 1.0)

    # 1) 과거 수익률 기반 평균/변동성 (최근 N일 평균 변화량)
    for w in [5, 10, 20, 60]:
        minp = max(3, w // 3)
        df[f"ret_mean_{w}"] = df[CHANGE_RATE_COL].rolling(window=w, min_periods=minp).mean()
        df[f"ret_std_{w}"] = df[CHANGE_RATE_COL].rolling(window=w, min_periods=minp).std()

    # 2) 갭(시가-전일종가) 의 N일 평균
    for w in [5, 10, 20]:
        minp = max(3, w // 3)
        df[f"gap_mean_{w}"] = df["gap"].rolling(window=w, min_periods=minp).mean()

    # 3) 가격 레벨의 장단기 평균/최고/최저 (추세·과열 정도)
    for w in [5, 20, 60]:
        minp = max(3, w // 3)
        # 현재 가격이 최근 고/저 대비 어느 정도인지 (브레이크아웃/과매수 판단용)
        df[f"close_to_ma_{w}"] = (df[CLOSE_COL] / (df[CLOSE_COL].rolling(window=w, min_periods=minp).mean() + 1.0) - 1) * 10
        df[f"close_to_max_{w}"] = (df[CLOSE_COL] / (df[CLOSE_COL].rolling(window=w, min_periods=minp).max() + 1.0) - 1) * 10
        df[f"close_to_min_{w}"] = (df[CLOSE_COL] / (df[CLOSE_COL].rolling(window=w, min_periods=minp).min() + 1.0) - 1) * 10

    df = df.dropna()

    # ===== Label 생성 =====
    df["label1"] = (df[CLOSE_COL].shift(-1) / df[OPEN_COL].shift(-1) - 1) * 10
    df["label2"] = (df[LOW_COL].shift(-1) >= df[OPEN_COL].shift(-1) * 0.988) * 1.0
    
    # 다음날 없는 마지막 행 제거
    df = df.dropna(subset=["label1"], how="any")
    df = df.dropna(subset=["label2"], how="any")

    # (요청대로) 나머지 컬럼은 그대로 둠
    return df

def build_dataset():
    all_dfs = []
    usable_tickers = []

    csv_files = list(RAW_DATA_DIR.glob("*.csv"))

    for csv_path in tqdm(csv_files, desc="Reading CSVs"):
        ticker = csv_path.stem  # 파일명(확장자 제외)을 ticker id로 사용
        tmp = pd.read_csv(csv_path)
        tmp[DATE_COL] = pd.to_datetime(tmp[DATE_COL])

        # 1) 2020-10-30 이전 데이터가 하나도 없는(즉, 이후에 상장한) 종목은 스킵
        if tmp[DATE_COL].min() > MIN_DATE:
            print(f"[SKIP] {csv_path.name} : 2020-10-30 이전 데이터가 없어 제외합니다.")
            continue

        if BPS_COL not in tmp.columns:
            tmp[BPS_COL] = np.nan
        if PER_COL not in tmp.columns:
            tmp[PER_COL] = np.nan
        if PBR_COL not in tmp.columns:
            tmp[PBR_COL] = np.nan
        if DIV_COL not in tmp.columns:
            tmp[DIV_COL] = np.nan
        if DPS_COL not in tmp.columns:
            tmp[DPS_COL] = np.nan
        if EPS_COL not in tmp.columns:
            tmp[EPS_COL] = np.nan
        if INST_COL not in tmp.columns:
            tmp[INST_COL] = np.nan
        if OTHER_CORP_COL not in tmp.columns:
            tmp[OTHER_CORP_COL] = np.nan
        if INDIV_COL not in tmp.columns:
            tmp[INDIV_COL] = np.nan
        if FOREIGN_COL not in tmp.columns:
            tmp[FOREIGN_COL] = np.nan
        if TOTAL_COL not in tmp.columns:
            tmp[TOTAL_COL] = np.nan
        if SHARES_OUT_COL not in tmp.columns:
            tmp[SHARES_OUT_COL] = np.nan
        if FOREIGN_HOLDING_COL not in tmp.columns:
            tmp[FOREIGN_HOLDING_COL] = np.nan
        if FOREIGN_OWNERSHIP_COL not in tmp.columns:
            tmp[FOREIGN_OWNERSHIP_COL] = np.nan
        if FOREIGN_LIMIT_COL not in tmp.columns:
            tmp[FOREIGN_LIMIT_COL] = np.nan
        if FOREIGN_LIMIT_RATIO_COL not in tmp.columns:
            tmp[FOREIGN_LIMIT_RATIO_COL] = np.nan

        # BPS가 NaN이면 1, 아니면 0
        tmp["bps_nan"] = tmp[BPS_COL].isna().astype(int)
        
        # INST가 NaN이면 1, 아니면 0
        tmp["inst_nan"] = tmp[INST_COL].isna().astype(int)
        
        # FOREIGN_HOLDING_COL이 NaN이면 1, 아니면 0
        tmp["foreign_nan"] = tmp[FOREIGN_HOLDING_COL].isna().astype(int)

        # 결측치 보간
        if pd.isna(tmp.loc[tmp.index[0], OPEN_COL]):
            tmp.loc[tmp.index[0], OPEN_COL] = 0.0
        if pd.isna(tmp.loc[tmp.index[0], HIGH_COL]):
            tmp.loc[tmp.index[0], HIGH_COL] = 0.0
        if pd.isna(tmp.loc[tmp.index[0], LOW_COL]):
            tmp.loc[tmp.index[0], LOW_COL] = 0.0
        if pd.isna(tmp.loc[tmp.index[0], CLOSE_COL]):
            tmp.loc[tmp.index[0], CLOSE_COL] = 0.0
        if pd.isna(tmp.loc[tmp.index[0], VOLUME_COL]):
            tmp.loc[tmp.index[0], VOLUME_COL] = 0.0
        if pd.isna(tmp.loc[tmp.index[0], CHANGE_RATE_COL]):
            tmp.loc[tmp.index[0], CHANGE_RATE_COL] = 0.0
        if pd.isna(tmp.loc[tmp.index[0], BPS_COL]):
            tmp.loc[tmp.index[0], BPS_COL] = 1.0
        if pd.isna(tmp.loc[tmp.index[0], PER_COL]):
            tmp.loc[tmp.index[0], PER_COL] = 0.0
        if pd.isna(tmp.loc[tmp.index[0], PBR_COL]):
            tmp.loc[tmp.index[0], PBR_COL] = 1.0
        if pd.isna(tmp.loc[tmp.index[0], DIV_COL]):
            tmp.loc[tmp.index[0], DIV_COL] = 0.0
        if pd.isna(tmp.loc[tmp.index[0], DPS_COL]):
            tmp.loc[tmp.index[0], DPS_COL] = 0.0
        if pd.isna(tmp.loc[tmp.index[0], EPS_COL]):
            tmp.loc[tmp.index[0], EPS_COL] = 0.0
        if pd.isna(tmp.loc[tmp.index[0], INST_COL]):
            tmp.loc[tmp.index[0], INST_COL] = 0.0
        if pd.isna(tmp.loc[tmp.index[0], OTHER_CORP_COL]):
            tmp.loc[tmp.index[0], OTHER_CORP_COL] = 0.0
        if pd.isna(tmp.loc[tmp.index[0], INDIV_COL]):
            tmp.loc[tmp.index[0], INDIV_COL] = 0.0
        if pd.isna(tmp.loc[tmp.index[0], FOREIGN_COL]):
            tmp.loc[tmp.index[0], FOREIGN_COL] = 0.0
        if pd.isna(tmp.loc[tmp.index[0], TOTAL_COL]):
            tmp.loc[tmp.index[0], TOTAL_COL] = 0.0
        if pd.isna(tmp.loc[tmp.index[0], SHARES_OUT_COL]):
            tmp.loc[tmp.index[0], SHARES_OUT_COL] = 1.0
        if pd.isna(tmp.loc[tmp.index[0], FOREIGN_HOLDING_COL]):
            tmp.loc[tmp.index[0], FOREIGN_HOLDING_COL] = 0.0
        if pd.isna(tmp.loc[tmp.index[0], FOREIGN_OWNERSHIP_COL]):
            tmp.loc[tmp.index[0], FOREIGN_OWNERSHIP_COL] = 0.0
        if pd.isna(tmp.loc[tmp.index[0], FOREIGN_LIMIT_COL]):
            tmp.loc[tmp.index[0], FOREIGN_LIMIT_COL] = tmp.loc[tmp.index[0], SHARES_OUT_COL]
        if pd.isna(tmp.loc[tmp.index[0], FOREIGN_LIMIT_RATIO_COL]):
            tmp.loc[tmp.index[0], FOREIGN_LIMIT_RATIO_COL] = 1.0
        tmp = tmp.ffill()

        df = preprocess_stock_df(tmp)
        df.to_csv(result_dir + f"{ticker}.csv", index=False, encoding="utf-8-sig")
        if not df.empty:
            all_dfs.append(df)
            usable_tickers.append(ticker)

    if not all_dfs:
        raise RuntimeError("처리된 종목이 없습니다. 경로나 파일을 확인해주세요.")

    data = pd.concat(all_dfs, ignore_index=True)

    # ===== NaN 개수 확인 + NaN 있는 행 제거 =====
    nan_counts = data.isna().sum()
    with pd.option_context("display.max_rows", None,
                           "display.max_columns", None):
        print("NaN counts per column:")
        print(nan_counts)

    # ===== metadata.pkl 저장 (usable_tickers만) =====
    meta = {"usable_tickers": usable_tickers}
    with open("metadata.pkl", "wb") as f:
        pickle.dump(meta, f)
    print("metadata.pkl 저장 완료 (usable_tickers만 포함)")

    return


if __name__ == "__main__":
    build_dataset()
