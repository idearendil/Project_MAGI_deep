import os
import glob
import json
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"   # Windows
plt.rcParams["axes.unicode_minus"] = False      # 마이너스 깨짐 방지

DATA_DIR = "preprocessed_data"
OUT_DIR  = "tensor_data"
HIST_DIR = os.path.join(OUT_DIR, "histograms")

SEQ_TOTAL_LEN = 80   # 슬라이스 길이
SEQ_LEN       = 20    # 최종 LSTM 입력 길이
MAX_WINDOW    = 60    # 보조지표 최대 window

MAX_PROFILE_ROWS = 300000  # 필요하면 늘리세요 (예: 2_000_000) / 제한 없애려면 None

OHLC = ["시가", "고가", "저가", "종가"]
VOL  = "거래량"


import numpy as np
import pandas as pd

def add_indicators(df: pd.DataFrame, max_window: int = 60) -> pd.DataFrame:
    """
    df: 길이 120 슬라이스(OHLC는 이미 마지막 시가=1000 기준 스케일링 된 상태 권장)
    max_window <= 60 조건을 지키는 보조지표들 추가
    """
    out = df.copy()
    eps = 1e-12

    # 필수 컬럼
    o = out["시가"]
    h = out["고가"]
    l = out["저가"]
    c = out["종가"]
    v = out["거래량"] if "거래량" in out.columns else None

    # -------------------------
    # 0) 기본 파생
    # -------------------------
    out["hl_range"] = (h - l) / (o + eps)
    out["oc_change"] = (c - o) / (o + eps)
    out["co_change"] = (c - c.shift(1)) / (c.shift(1) + eps)
    out["logret_1"] = np.log(c + eps).diff(1)

    # multi-horizon returns / momentum
    for k in [2, 3, 5, 10, 20, 60]:
        if k <= max_window:
            out[f"ret_{k}"] = c.pct_change(k)
            out[f"logret_{k}"] = np.log(c + eps).diff(k)
            out[f"mom_{k}"] = c - c.shift(k)
            out[f"roc_{k}"] = (c / (c.shift(k) + eps)) - 1.0

    # -------------------------
    # 1) 이동평균/추세(EMA/SMA) + 거리
    # -------------------------
    for w in [5, 10, 20, 60]:
        if w <= max_window:
            sma = c.rolling(w).mean()
            std = c.rolling(w).std()

            out[f"sma_{w}"] = sma
            out[f"std_{w}"] = std
            out[f"zscore_{w}"] = (c - sma) / (std + eps)
            out[f"dist_sma_{w}"] = (c - sma) / (sma + eps)

            # Bollinger Bands
            out[f"bb_mid_{w}"] = sma
            out[f"bb_up_{w}"] = sma + 2.0 * std
            out[f"bb_dn_{w}"] = sma - 2.0 * std
            out[f"bb_width_{w}"] = (out[f"bb_up_{w}"] - out[f"bb_dn_{w}"]) / (sma + eps)
            out[f"bb_pos_{w}"] = (c - out[f"bb_dn_{w}"]) / (out[f"bb_up_{w}"] - out[f"bb_dn_{w}"] + eps)

            # Donchian Channel
            dc_up = h.rolling(w).max()
            dc_dn = l.rolling(w).min()
            out[f"donch_up_{w}"] = dc_up
            out[f"donch_dn_{w}"] = dc_dn
            out[f"donch_width_{w}"] = (dc_up - dc_dn) / (sma + eps)
            out[f"donch_pos_{w}"] = (c - dc_dn) / (dc_up - dc_dn + eps)

    # EMA (ewm은 NaN이 거의 없지만, 초반은 안정화 위해 min_periods 사용)
    for span in [5, 12, 26, 60]:
        if span <= max_window:
            out[f"ema_{span}"] = c.ewm(span=span, adjust=False, min_periods=span).mean()
            out[f"dist_ema_{span}"] = (c - out[f"ema_{span}"]) / (out[f"ema_{span}"] + eps)

    # MACD (12/26/9) (span들 모두 <=60이라 OK)
    ema12 = c.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = c.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd"] = macd
    out["macd_signal"] = signal
    out["macd_hist"] = macd - signal

    # -------------------------
    # 2) 변동성(rolling/ATR) + 채널(Keltner)
    # -------------------------
    prev_close = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_close).abs(), (l - prev_close).abs()], axis=1).max(axis=1)
    out["tr"] = tr

    out = out.copy()

    for w in [14, 20, 60]:
        if w <= max_window:
            out[f"atr_{w}"] = tr.rolling(w).mean()
            out[f"volatility_{w}"] = out["logret_1"].rolling(w).std()

    # Keltner Channel (EMA20 +/- 2*ATR20) : 20, 20 모두 <=60
    ema20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
    atr20 = tr.rolling(20).mean()
    out["kelt_mid_20"] = ema20
    out["kelt_up_20"] = ema20 + 2.0 * atr20
    out["kelt_dn_20"] = ema20 - 2.0 * atr20
    out["kelt_width_20"] = (out["kelt_up_20"] - out["kelt_dn_20"]) / (ema20 + eps)
    out["kelt_pos_20"] = (c - out["kelt_dn_20"]) / (out["kelt_up_20"] - out["kelt_dn_20"] + eps)

    # -------------------------
    # 3) 모멘텀/오실레이터(RSI/Stoch/Williams/CCI)
    # -------------------------
    # RSI(14)
    delta = c.diff(1)
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / (avg_loss + eps)
    out["rsi_14"] = 100 - (100 / (1 + rs))

    # Stochastic (14)
    low14 = l.rolling(14).min()
    high14 = h.rolling(14).max()
    out["stoch_k_14"] = 100 * (c - low14) / (high14 - low14 + eps)
    out["stoch_d_14"] = out["stoch_k_14"].rolling(3).mean()

    # Williams %R (14)
    out["willr_14"] = -100 * (high14 - c) / (high14 - low14 + eps)

    # CCI(20)
    tp = (h + l + c) / 3.0
    tp_sma = tp.rolling(20).mean()
    md = (tp - tp_sma).abs().rolling(20).mean()
    out["cci_20"] = (tp - tp_sma) / (0.015 * (md + eps))

    # -------------------------
    # 4) 추세강도(ADX, DI) (14)
    # -------------------------
    up_move = h.diff(1)
    down_move = (-l.diff(1))
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr14 = tr.rolling(14).sum()
    plus_di = 100 * (pd.Series(plus_dm, index=out.index).rolling(14).sum() / (tr14 + eps))
    minus_di = 100 * (pd.Series(minus_dm, index=out.index).rolling(14).sum() / (tr14 + eps))
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + eps)
    out["plus_di_14"] = plus_di
    out["minus_di_14"] = minus_di
    out["adx_14"] = dx.rolling(14).mean()

    # -------------------------
    # 5) 거래량 기반(가능할 때만): OBV / CMF / MFI / VWAP
    # -------------------------
    if v is not None:
        # OBV
        direction = np.sign(c.diff(1)).fillna(0.0)
        out["obv"] = (direction * v).cumsum()

        # CMF(20): (Money Flow Volume)/Volume
        mfm = ((c - l) - (h - c)) / (h - l + eps)   # Money Flow Multiplier
        mfv = mfm * v
        out["cmf_20"] = mfv.rolling(20).sum() / (v.rolling(20).sum() + eps)

        # MFI(14)
        tp = (h + l + c) / 3.0
        raw_mf = tp * v
        pos_mf = raw_mf.where(tp.diff(1) > 0, 0.0)
        neg_mf = raw_mf.where(tp.diff(1) < 0, 0.0)
        mfr = pos_mf.rolling(14).sum() / (neg_mf.rolling(14).sum() + eps)
        out["mfi_14"] = 100 - (100 / (1 + mfr))

        # VWAP(20) (누적형이 아니라 rolling VWAP)
        out["vwap_20"] = (tp.rolling(20).apply(lambda x: 1.0, raw=True) * 0)  # placeholder
        num = (tp * v).rolling(20).sum()
        den = v.rolling(20).sum()
        out["vwap_20"] = num / (den + eps)
        out["dist_vwap_20"] = (c - out["vwap_20"]) / (out["vwap_20"] + eps)

        # volume stats
        for w in [5, 20, 60]:
            if w <= max_window:
                out[f"vol_ma_{w}"] = v.rolling(w).mean()
                out[f"vol_std_{w}"] = v.rolling(w).std()
                out[f"vol_z_{w}"] = (v - out[f"vol_ma_{w}"]) / (out[f"vol_std_{w}"] + eps)

    return out


def make_sequences_from_df(df: pd.DataFrame, profile_frames: list):
    """
    df 전체에서 슬라이딩으로 (SEQ_TOTAL_LEN=120) 슬라이스를 만들고,
    각 슬라이스 -> 보조지표 추가 -> 뒤 60행만 텐서화 -> split 분류
    """
    train_list, val_list, test_list = [], [], []
    feature_cols_ref = None

    # 날짜 오름차순 정렬
    df = df.sort_values("날짜").reset_index(drop=True)

    # 슬라이딩 윈도우
    for end in range(SEQ_TOTAL_LEN - 1, len(df)):
        sl = df.iloc[end - SEQ_TOTAL_LEN + 1 : end + 1].copy()

        # 마지막 날짜로 split 결정 (날짜는 drop하기 전 사용)
        last_date = sl["날짜"].iloc[-1]
        year = int(last_date.year)

        # OHLC 스케일링: 마지막 행 '시가'가 1000이 되도록
        last_open = sl["시가"].iloc[-1]
        if not np.isfinite(last_open) or last_open == 0:
            continue
        scale = 1000.0 / float(last_open)
        for c in OHLC:
            if c in sl.columns:
                sl[c] = sl[c] * scale

        # 보조지표 추가 (window<=60)
        sl = add_indicators(sl)

        # "날짜" drop
        sl = sl.drop(columns=["날짜"])

        # 최종 입력은 뒤 60행만
        sl_tail = sl.tail(SEQ_LEN)

        # 120를 뽑고 window<=60만 쓰면 일반적으로 여기엔 NaN이 없어야 함.
        # 그래도 안전하게 NaN 있으면 skip
        if sl_tail.isna().any().any():
            print("ERROR!!! NaN in the last sequence")
            nan_counts = sl_tail.isna().sum()
            print(nan_counts[nan_counts > 0])
            continue

        # feature column 통일 체크
        if feature_cols_ref is None:
            feature_cols_ref = sl_tail.columns.tolist()
        else:
            # 컬럼 불일치 시 해당 슬라이스는 스킵(또는 맞춰서 재정렬)
            if sl_tail.columns.tolist() != feature_cols_ref:
                sl_tail = sl_tail.reindex(columns=feature_cols_ref)
                if sl_tail.isna().any().any():
                    continue
        
        profile_frames.append(sl_tail)

        x = sl_tail.to_numpy(dtype=np.float32)  # (60, F)

        if year == 2024:
            val_list.append(x)
        elif year == 2025:
            test_list.append(x)
        else:
            train_list.append(x)

    return train_list, val_list, test_list, feature_cols_ref


def save_histograms(df_all: pd.DataFrame, out_dir: str, bins: int = 200):
    os.makedirs(out_dir, exist_ok=True)

    for col in df_all.columns:
        s = df_all[col].replace([np.inf, -np.inf], np.nan).dropna()
        if s.empty:
            continue

        plt.figure()
        plt.hist(s.to_numpy(), bins=bins)
        plt.title(col)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{col}.png"), dpi=160)
        plt.close()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(HIST_DIR, exist_ok=True)

    train_all, val_all, test_all = [], [], []
    feature_cols = None

    profile_frames = []

    csv_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {DATA_DIR}")

    for fp in tqdm(csv_files, desc="Converting CSVs"):
        df = pd.read_csv(fp)
        df = df.drop(columns=["index"])

        df["날짜"] = pd.to_datetime(df["날짜"], errors="coerce")

        tr, va, te, cols = make_sequences_from_df(df, profile_frames)

        if cols is None:
            continue

        if feature_cols is None:
            feature_cols = cols
        else:
            # 파일마다 컬럼구성이 다르면 통일이 깨질 수 있음
            if cols != feature_cols:
                raise ValueError(
                    "Feature columns mismatch between files.\n"
                    f"Expected: {feature_cols}\nGot: {cols}\nFile: {fp}"
                )

        train_all.extend(tr)
        val_all.extend(va)
        test_all.extend(te)

    if profile_frames:
        # 너무 많으면 샘플링
        df_profile = pd.concat(profile_frames, ignore_index=True)
        if (MAX_PROFILE_ROWS is not None) and (len(df_profile) > MAX_PROFILE_ROWS):
            df_profile = df_profile.sample(n=MAX_PROFILE_ROWS, random_state=42)

        save_histograms(df_profile, HIST_DIR, bins=200)
        print(f"[OK] Histograms saved to: {HIST_DIR} (rows used: {len(df_profile):,})")
    else:
        print("[WARN] No profile frames collected; histograms not generated.")

    # 텐서로 변환 (N, 60, F)
    train_tensor = torch.tensor(np.stack(train_all), dtype=torch.float32) if train_all else torch.empty((0, SEQ_LEN, len(feature_cols)), dtype=torch.float32)
    val_tensor   = torch.tensor(np.stack(val_all),   dtype=torch.float32) if val_all   else torch.empty((0, SEQ_LEN, len(feature_cols)), dtype=torch.float32)
    test_tensor  = torch.tensor(np.stack(test_all),  dtype=torch.float32) if test_all  else torch.empty((0, SEQ_LEN, len(feature_cols)), dtype=torch.float32)

    # 저장
    torch.save({"X": train_tensor, "feature_cols": feature_cols}, os.path.join(OUT_DIR, "train.pt"))
    torch.save({"X": val_tensor,   "feature_cols": feature_cols}, os.path.join(OUT_DIR, "val.pt"))
    torch.save({"X": test_tensor,  "feature_cols": feature_cols}, os.path.join(OUT_DIR, "test.pt"))

    # 메타 저장(선택)
    meta = {
        "seq_total_len": SEQ_TOTAL_LEN,
        "seq_len": SEQ_LEN,
        "max_window": MAX_WINDOW,
        "num_features": len(feature_cols),
        "feature_cols": feature_cols,
        "counts": {"train": int(train_tensor.shape[0]), "val": int(val_tensor.shape[0]), "test": int(test_tensor.shape[0])}
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("Saved:")
    print(" -", os.path.join(OUT_DIR, "train.pt"), train_tensor.shape)
    print(" -", os.path.join(OUT_DIR, "val.pt"),   val_tensor.shape)
    print(" -", os.path.join(OUT_DIR, "test.pt"),  test_tensor.shape)
    print(" -", os.path.join(OUT_DIR, "meta.json"))


if __name__ == "__main__":
    main()
