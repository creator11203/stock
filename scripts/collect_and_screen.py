import ast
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

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Referer": "https://finance.naver.com/",
}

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


def parse_sise_rows(text: str):
    cleaned = text.strip()
    if not cleaned:
        return []
    try:
        return ast.literal_eval(cleaned)
    except Exception:
        pass
    try:
        return json.loads(cleaned.replace("'", '"'))
    except Exception:
        return []


def fetch_naver_daily(code: str, count: int = 360) -> pd.DataFrame:
    start_date = (datetime.now() - timedelta(days=520)).strftime("%Y%m%d")
    end_date = datetime.now().strftime("%Y%m%d")
    url = (
        "https://api.finance.naver.com/siseJson.naver"
        f"?symbol={code}&requestType=1&startTime={start_date}&endTime={end_date}&timeframe=day"
    )

    last_err = None
    for attempt in range(2):
        try:
            res = requests.get(url, headers=HEADERS, timeout=15)
            res.raise_for_status()
            raw_bytes = res.content
            try:
                text = raw_bytes.decode("euc-kr")
            except UnicodeDecodeError:
                text = raw_bytes.decode("utf-8", errors="replace")

            rows = parse_sise_rows(text)
            if len(rows) <= 1:
                return pd.DataFrame()

            cols = [str(c).strip() for c in rows[0]]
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
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * (attempt + 1))

    raise RuntimeError(f"fetch failed for {code}: {last_err}")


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

        # 2. 기준봉 이후 1/3 지점 이탈 없이 유지 (하단 기준 1/3 종가 기준)
        support_price = row["open"] + (row["close"] - row["open"]) / 3.0
        after = df.iloc[idx + 1 :]
        if len(after) > 0 and (after["close"] < support_price).any():
            continue

        last = df.iloc[-1]
        d_str = str(row["date"]).strip()
        fmt_date = f"{d_str[:4]}-{d_str[4:6]}-{d_str[6:8]}" if len(d_str) == 8 else d_str
        return {
            "signal_date": fmt_date,
            "gain_pct": round(float(gain_pct), 2),
            "support_price": int(round(support_price)),
            "ma240": int(round(last["ma240"])),
            "close": int(round(last["close"])),
        }
    return None


def main():
    items = []
    ok_count = 0
    for code, name in UNIVERSE:
        try:
            df = fetch_naver_daily(code)
            if df.empty:
                continue
            ok_count += 1

            candles = []
            for _, r in df.tail(260).iterrows():
                d = str(r["date"]).strip()
                t = f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else d
                candles.append(
                    {
                        "time": t,
                        "open": float(r["open"]),
                        "high": float(r["high"]),
                        "low": float(r["low"]),
                        "close": float(r["close"]),
                        "volume": float(r["volume"]),
                    }
                )
            (CANDLES_DIR / f"{code}.json").write_text(
                json.dumps(candles, ensure_ascii=False), encoding="utf-8"
            )

            sig = check_signal(df)
            if sig:
                items.append({"code": code, "name": name, **sig})
            time.sleep(0.25)
        except Exception as exc:
            print(f"[WARN] {code} {name}: {exc}")

    kst = timezone(timedelta(hours=9))
    out = {
        "updated_at": datetime.now(kst).isoformat(timespec="seconds"),
        "fetched_count": ok_count,
        "items": items,
    }
    (DATA_DIR / "screener.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Done. Fetched: {ok_count}/{len(UNIVERSE)}, Matched: {len(items)}")


if __name__ == "__main__":
    main()
