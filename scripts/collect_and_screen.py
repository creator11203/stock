import ast
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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

LOOKBACK_DAYS = 30
MAX_WORKERS = 6


def fetch_market_tickers(sosok: int, market_name: str) -> list[tuple[str, str, str]]:
    """sosok=0: KOSPI, sosok=1: KOSDAQ"""
    tickers: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    for page in range(1, 65):
        url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok={sosok}&page={page}"
        try:
            res = requests.get(url, headers=HEADERS, timeout=15)
            html = res.content.decode("euc-kr", errors="replace")
            if page == 1:
                print(f"[DEBUG] {market_name} p1 status={res.status_code} len={len(html)}")
            res.raise_for_status()
        except Exception as exc:
            print(f"[WARN] {market_name} page {page} fetch failed: {exc}")
            break

        matches = re.findall(r'code=(\d{6})["\'][^>]*>([^<]+)</a>', html)
        if not matches:
            if page == 1:
                print(f"[WARN] {market_name} p1 snippet={html[:200]!r}")
            break

        added = 0
        for code, name in matches:
            name = name.strip()
            if code not in seen and name:
                seen.add(code)
                tickers.append((code, name, market_name))
                added += 1

        if added == 0:
            break
        time.sleep(0.08)

    print(f"[INFO] {market_name} tickers: {len(tickers)}")
    return tickers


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


def fetch_naver_daily(code: str, count: int = 340) -> pd.DataFrame:
    start_date = (datetime.now() - timedelta(days=540)).strftime("%Y%m%d")
    end_date = datetime.now().strftime("%Y%m%d")
    url = (
        "https://api.finance.naver.com/siseJson.naver"
        f"?symbol={code}&requestType=1&startTime={start_date}&endTime={end_date}&timeframe=day"
    )

    for attempt in range(2):
        try:
            res = requests.get(url, headers=HEADERS, timeout=15)
            res.raise_for_status()
            raw = res.content.decode("euc-kr", errors="replace")
            rows = parse_sise_rows(raw)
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
        except Exception:
            time.sleep(0.5 * (attempt + 1))

    return pd.DataFrame()


def check_signal(df: pd.DataFrame, lookback_days: int = LOOKBACK_DAYS):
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

        # 2. 기준봉 이후 1/3 지점 이탈 없이 유지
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


def build_candles(df: pd.DataFrame) -> list[dict]:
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
    return candles


def process_one(ticker: tuple[str, str, str]):
    code, name, market = ticker
    df = fetch_naver_daily(code)
    if df.empty:
        return None
    sig = check_signal(df)
    if not sig:
        return None
    return (
        {"code": code, "name": name, "market": market, **sig},
        build_candles(df),
    )


def main():
    universe = fetch_market_tickers(0, "KOSPI") + fetch_market_tickers(1, "KOSDAQ")
    print(f"Universe loaded: {len(universe)}")
    if not universe:
        print("[ERROR] Universe is empty. Keeping existing data/screener.json.")
        return

    for old_file in CANDLES_DIR.glob("*.json"):
        old_file.unlink()

    items = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(process_one, t) for t in universe]
        for fut in as_completed(futures):
            res = fut.result()
            if not res:
                continue
            item, candles = res
            items.append(item)
            (CANDLES_DIR / f"{item['code']}.json").write_text(
                json.dumps(candles, ensure_ascii=False), encoding="utf-8"
            )

    items.sort(key=lambda x: (x["signal_date"], x["gain_pct"]), reverse=True)

    kst = timezone(timedelta(hours=9))
    out = {
        "updated_at": datetime.now(kst).isoformat(timespec="seconds"),
        "scanned_count": len(universe),
        "matched_count": len(items),
        "items": items,
    }
    (DATA_DIR / "screener.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Done. Scanned: {len(universe)}, Matched: {len(items)}")


if __name__ == "__main__":
    main()
