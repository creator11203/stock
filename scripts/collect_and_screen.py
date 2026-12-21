import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CANDLES_DIR = DATA_DIR / "candles"
CANDLES_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0"}

# 초기 테스트용 유니버스 (원하는 종목코드/명 추가 가능)
UNIVERSE = [
    ("005930", "삼성전자"),
    ("000660", "SK하이닉스"),
    ("373220", "LG에너지솔루션"),
    ("207940", "삼성바이오로직스"),
    ("005380", "현대차"),
    ("000270", "기아"),
    ("068270", "셀트리온"),
    ("035420", "NAVER"),
    ("035720", "카카오"),
    ("006400", "삼성SDI"),
]


def fetch_naver_daily(code: str, count: int = 360) -> pd.DataFrame:
    url = (
        "https://api.finance.naver.com/siseJson.naver"
        f"?symbol={code}&requestType=1&startTime=20240101&endTime=20991231&timeframe=day"
    )
    res = requests.get(url, headers=HEADERS, timeout=15)
    res.raise_for_status()
    raw = res.text.strip().replace("'", '"')
    rows = json.loads(raw)
    if len(rows) <= 1:
        return pd.DataFrame()

    cols = [c.strip() for c in rows[0]]
    df = pd.DataFrame(rows[1:], columns=cols).rename(
        columns={
            "날짜": "date",
            "시가": "open",
            "고가": "high",
            "저가": "low",
            "종가": "close",
            "거래량": "volume",
        }
    )
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close"]).reset_index(drop=True)
    return df.tail(count).reset_index(drop=True)


def check_signal(df: pd.DataFrame, lookback_days: int = 30):
    if len(df) < 250:
        return None
    df = df.copy()
    df["ma240"] = df["close"].rolling(240).mean()
    df["prev_close"] = df["close"].shift(1)
    df["prev_ma240"] = df["ma240"].shift(1)

    start_idx = max(240, len(df) - lookback_days)
    for idx in range(len(df) - 2, start_idx - 1, -1):
        row = df.iloc[idx]
        if pd.isna(row["ma240"]) or pd.isna(row["prev_ma240"]) or pd.isna(row["prev_close"]):
            continue

        # 1. 6% 이상 양봉
        is_bull = row["close"] > row["open"]
        gain_pct = (row["close"] / row["prev_close"] - 1.0) * 100.0
        if not (is_bull and gain_pct >= 6.0):
            continue

        # 3. 240일선 돌파
        broke_240 = row["prev_close"] < row["prev_ma240"] and row["close"] > row["ma240"]
        if not broke_240:
            continue

        #
