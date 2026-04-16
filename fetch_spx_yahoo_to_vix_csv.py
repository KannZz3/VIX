from __future__ import annotations

import argparse
import json
import time as pytime
from datetime import datetime, timedelta
from pathlib import Path
from typing import List

import pandas as pd
import yfinance as yf


def is_third_friday(dt: pd.Timestamp) -> bool:
    return dt.weekday() == 4 and 15 <= dt.day <= 21


def infer_settlement(expiry: pd.Timestamp) -> str:
    return "AM" if is_third_friday(expiry) else "PM"


def retry_get_options(ticker: yf.Ticker, attempts: int = 3, sleep_seconds: float = 2.0) -> List[str]:
    last_err = None
    for i in range(attempts):
        try:
            exps = list(ticker.options)
            if exps:
                return exps
        except Exception as e:
            last_err = e
        pytime.sleep(sleep_seconds * (i + 1))
    raise RuntimeError(f"Failed to fetch option expiries. Last error: {last_err}")


def retry_get_chain(ticker: yf.Ticker, expiry: str, attempts: int = 3, sleep_seconds: float = 2.0):
    last_err = None
    for i in range(attempts):
        try:
            chain = ticker.option_chain(expiry)
            return chain
        except Exception as e:
            last_err = e
        pytime.sleep(sleep_seconds * (i + 1))
    raise RuntimeError(f"Failed to fetch option chain for {expiry}. Last error: {last_err}")


def fetch_spx_chain(symbol: str, min_expiry: str | None = None, max_expiry: str | None = None) -> pd.DataFrame:
    ticker = yf.Ticker(symbol)
    expiries = retry_get_options(ticker)

    min_expiry_ts = pd.Timestamp(min_expiry).normalize() if min_expiry else None
    max_expiry_ts = pd.Timestamp(max_expiry).normalize() if max_expiry else None

    all_frames = []

    try:
        underlying_last = ticker.history(period="1d")["Close"].iloc[-1]
    except Exception:
        underlying_last = None

    for expiry in expiries:
        exp_ts = pd.Timestamp(expiry).normalize()

        if min_expiry_ts is not None and exp_ts < min_expiry_ts:
            continue
        if max_expiry_ts is not None and exp_ts > max_expiry_ts:
            continue

        chain = retry_get_chain(ticker, expiry)
        calls = chain.calls.copy()
        puts = chain.puts.copy()

        if calls.empty and puts.empty:
            continue

        calls = calls.rename(columns={
            "strike": "strike",
            "bid": "call_bid",
            "ask": "call_ask",
            "lastPrice": "call_last",
            "volume": "call_volume",
            "openInterest": "call_open_interest",
            "contractSymbol": "call_contract_symbol",
        })

        puts = puts.rename(columns={
            "strike": "strike",
            "bid": "put_bid",
            "ask": "put_ask",
            "lastPrice": "put_last",
            "volume": "put_volume",
            "openInterest": "put_open_interest",
            "contractSymbol": "put_contract_symbol",
        })

        use_call_cols = [c for c in [
            "strike", "call_bid", "call_ask", "call_last",
            "call_volume", "call_open_interest", "call_contract_symbol"
        ] if c in calls.columns]

        use_put_cols = [c for c in [
            "strike", "put_bid", "put_ask", "put_last",
            "put_volume", "put_open_interest", "put_contract_symbol"
        ] if c in puts.columns]

        merged = pd.merge(
            calls[use_call_cols],
            puts[use_put_cols],
            on="strike",
            how="outer"
        )

        merged["expiry"] = exp_ts
        merged["settlement"] = infer_settlement(exp_ts)
        merged["yahoo_symbol"] = symbol
        merged["underlying_last"] = underlying_last

        all_frames.append(merged)

    if not all_frames:
        raise RuntimeError("No option chain data fetched from Yahoo.")

    out = pd.concat(all_frames, ignore_index=True)

    numeric_cols = [
        "strike", "call_bid", "call_ask", "put_bid", "put_ask",
        "call_last", "put_last", "call_volume", "put_volume",
        "call_open_interest", "put_open_interest", "underlying_last"
    ]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    out["expiry"] = pd.to_datetime(out["expiry"]).dt.normalize()

    out = out.dropna(subset=["expiry", "strike"])
    out = out[out["strike"] > 0]

    if "call_bid" in out.columns and "call_ask" in out.columns:
        out = out[(out["call_bid"].isna()) | (out["call_ask"].isna()) | (out["call_ask"] >= out["call_bid"])]
    if "put_bid" in out.columns and "put_ask" in out.columns:
        out = out[(out["put_bid"].isna()) | (out["put_ask"].isna()) | (out["put_ask"] >= out["put_bid"])]

    out = out.sort_values(["expiry", "strike"]).reset_index(drop=True)

    preferred_cols = [
        "expiry", "strike", "call_bid", "call_ask", "put_bid", "put_ask",
        "settlement", "call_last", "put_last", "call_volume", "put_volume",
        "call_open_interest", "put_open_interest", "call_contract_symbol",
        "put_contract_symbol", "yahoo_symbol", "underlying_last"
    ]
    final_cols = [c for c in preferred_cols if c in out.columns]
    return out[final_cols].copy()


def build_metadata(df: pd.DataFrame, symbol: str) -> dict:
    expiries = sorted(df["expiry"].dt.strftime("%Y-%m-%d").unique().tolist())
    return {
        "symbol": symbol,
        "num_rows": int(len(df)),
        "num_expiries": int(len(expiries)),
        "expiries": expiries,
        "columns": df.columns.tolist(),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Fetch Yahoo ^SPX option chain and save normalized CSV for VIX.")
    parser.add_argument("--symbol", default="^SPX", help='Yahoo symbol, default "^SPX"')
    parser.add_argument("--min-expiry", default=None, help="Minimum expiry date, e.g. 2025-04-02")
    parser.add_argument("--max-expiry", default=None, help="Maximum expiry date, e.g. 2025-06-30")
    parser.add_argument("--out-csv", required=True, help="Output CSV path")
    parser.add_argument("--meta-json", default=None, help="Optional metadata JSON output path")
    return parser.parse_args()


def main():
    args = parse_args()

    df = fetch_spx_chain(
        symbol=args.symbol,
        min_expiry=args.min_expiry,
        max_expiry=args.max_expiry,
    )

    out_csv = Path(args.out_csv)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print(f"Saved CSV to: {out_csv.resolve()}")
    print(f"Rows: {len(df)}")
    print(f"Expiries: {df['expiry'].nunique()}")

    if args.meta_json:
        meta = build_metadata(df, args.symbol)
        meta_path = Path(args.meta_json)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"Saved metadata to: {meta_path.resolve()}")


if __name__ == "__main__":
    main()