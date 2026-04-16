from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time as pytime
from dataclasses import dataclass, asdict
from datetime import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.interpolate import CubicSpline
except Exception:  # pragma: no cover
    CubicSpline = None


MINUTES_PER_YEAR = 525_600
MINUTES_PER_DAY = 1_440
TARGET_DAYS = 30
TARGET_MINUTES = TARGET_DAYS * MINUTES_PER_DAY

LOG = logging.getLogger("vix_calc")


@dataclass
class TermResult:
    expiry: str
    settlement: str
    T: float
    N_minutes: int
    R: float
    F: float
    K0: float
    variance: float
    num_strikes: int


class DataSourceError(RuntimeError):
    pass


class Retry:
    @staticmethod
    def run(func, attempts: int = 3, sleep_seconds: float = 1.5, *args, **kwargs):
        last_err = None
        for i in range(attempts):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_err = e
                if i < attempts - 1:
                    pytime.sleep(sleep_seconds * (i + 1))
        raise last_err


class RateCurve:
    """
    Expected columns:
      days, rate
    where rate is annualized decimal (e.g. 0.045 for 4.5%)
    """

    def __init__(self, curve_df: pd.DataFrame, method: str = "spline") -> None:
        curve_df = curve_df.copy()
        curve_df["days"] = pd.to_numeric(curve_df["days"], errors="coerce")
        curve_df["rate"] = pd.to_numeric(curve_df["rate"], errors="coerce")
        curve_df = curve_df.dropna(subset=["days", "rate"]).sort_values("days")
        if curve_df.empty:
            raise ValueError("Rate curve is empty after cleaning.")
        self.df = curve_df
        self.method = method.lower()

    def get_rate(self, target_days: float) -> float:
        x = self.df["days"].to_numpy(dtype=float)
        y = self.df["rate"].to_numpy(dtype=float)

        if len(x) == 1:
            return float(y[0])

        if target_days <= x.min():
            return float(y[0])
        if target_days >= x.max():
            return float(y[-1])

        if self.method == "spline" and CubicSpline is not None and len(x) >= 3:
            spline = CubicSpline(x, y, bc_type="natural")
            return float(spline(target_days))

        return float(np.interp(target_days, x, y))


class OptionChainNormalizer:
    """
    Normalize option chain into wide format:
      expiry, strike, call_bid, call_ask, put_bid, put_ask, settlement

    Accepted local CSV shapes:
    1) wide:
       expiry,strike,call_bid,call_ask,put_bid,put_ask,settlement
    2) long:
       expiry,strike,option_type,bid,ask,settlement
    """

    REQUIRED_WIDE = {"expiry", "strike", "call_bid", "call_ask", "put_bid", "put_ask"}

    @classmethod
    def from_local_csv(cls, path: str | Path, default_settlement: str = "PM") -> pd.DataFrame:
        df = pd.read_csv(path)
        return cls.normalize(df, default_settlement=default_settlement)

    @classmethod
    def normalize(cls, df: pd.DataFrame, default_settlement: str = "PM") -> pd.DataFrame:
        df = df.copy()
        df.columns = [str(c).strip().lower() for c in df.columns]

        if cls.REQUIRED_WIDE.issubset(set(df.columns)):
            out = df.copy()
        elif {"expiry", "strike", "option_type", "bid", "ask"}.issubset(set(df.columns)):
            out = cls._pivot_long_to_wide(df)
        else:
            raise ValueError(
                "Unsupported option chain format. Need wide columns "
                "{expiry,strike,call_bid,call_ask,put_bid,put_ask[,settlement]} "
                "or long columns {expiry,strike,option_type,bid,ask[,settlement]}."
            )

        if "settlement" not in out.columns:
            out["settlement"] = default_settlement

        out["expiry"] = pd.to_datetime(out["expiry"]).dt.normalize()
        out["settlement"] = out["settlement"].astype(str).str.upper()
        out["strike"] = pd.to_numeric(out["strike"], errors="coerce")
        for c in ["call_bid", "call_ask", "put_bid", "put_ask"]:
            out[c] = pd.to_numeric(out[c], errors="coerce")

        out = out.dropna(subset=["expiry", "strike", "call_bid", "call_ask", "put_bid", "put_ask", "settlement"])
        out = out[(out["strike"] > 0)]
        out = out[(out["call_ask"] >= out["call_bid"]) & (out["put_ask"] >= out["put_bid"])]
        out = out.drop_duplicates(subset=["expiry", "strike"], keep="last")
        out = out.sort_values(["expiry", "strike"]).reset_index(drop=True)
        if out.empty:
            raise ValueError("No valid rows after cleaning option chain.")
        return out

    @staticmethod
    def _pivot_long_to_wide(df: pd.DataFrame) -> pd.DataFrame:
        tmp = df.copy()
        tmp["option_type"] = tmp["option_type"].astype(str).str.lower().str[0]
        if not set(tmp["option_type"]).issubset({"c", "p"}):
            raise ValueError("option_type must map to call/put.")
        settlement_cols = ["settlement"] if "settlement" in tmp.columns else []
        idx_cols = ["expiry", "strike"] + settlement_cols

        bid_piv = tmp.pivot_table(index=idx_cols, columns="option_type", values="bid", aggfunc="last")
        ask_piv = tmp.pivot_table(index=idx_cols, columns="option_type", values="ask", aggfunc="last")

        out = bid_piv.join(ask_piv, lsuffix="_bid", rsuffix="_ask").reset_index()
        rename_map = {
            "c_bid": "call_bid",
            "p_bid": "put_bid",
            "c_ask": "call_ask",
            "p_ask": "put_ask",
        }
        out = out.rename(columns=rename_map)
        return out


class YahooAdapter:
    """
    Pulls chains using yfinance for a ticker supported by Yahoo option chains.
    """

    @staticmethod
    def fetch_option_chain(
        ticker: str,
        valuation_dt: pd.Timestamp,
        default_settlement: str = "PM",
    ) -> pd.DataFrame:
        import yfinance as yf

        tkr = yf.Ticker(ticker)
        expiries = Retry.run(lambda: list(tkr.options), attempts=3)
        if not expiries:
            raise DataSourceError(f"Yahoo returned no option expiries for {ticker}.")

        frames: List[pd.DataFrame] = []
        for expiry in expiries:
            exp_ts = pd.Timestamp(expiry).normalize()
            if exp_ts < valuation_dt.normalize():
                continue

            chain = Retry.run(lambda e=expiry: tkr.option_chain(e), attempts=3)
            c = chain.calls.copy()
            p = chain.puts.copy()

            c = c.rename(columns={"bid": "call_bid", "ask": "call_ask", "strike": "strike"})
            p = p.rename(columns={"bid": "put_bid", "ask": "put_ask", "strike": "strike"})

            merged = pd.merge(
                c[["strike", "call_bid", "call_ask"]],
                p[["strike", "put_bid", "put_ask"]],
                on="strike",
                how="outer",
            )
            merged["expiry"] = exp_ts
            merged["settlement"] = default_settlement
            frames.append(merged)

        if not frames:
            raise DataSourceError(f"No future expiries found for {ticker} on Yahoo.")
        return OptionChainNormalizer.normalize(pd.concat(frames, ignore_index=True), default_settlement=default_settlement)


class BloombergCsvAdapter:
    """
    Reads a Bloomberg-exported CSV that can be either:
    - already in normalized wide/long format, or
    - a table with Bloomberg-style bid/ask columns that you pre-map before normalization.

    For direct Bloomberg API, see BloombergBlpapiAdapter below.
    """

    @staticmethod
    def fetch_option_chain(path: str | Path, default_settlement: str = "PM") -> pd.DataFrame:
        return OptionChainNormalizer.from_local_csv(path, default_settlement=default_settlement)


class BloombergBlpapiAdapter:
    """
    Skeleton for direct Bloomberg API usage.
    This keeps the project production-ready without forcing blpapi at install time.

    You will usually query:
      - option chain members
      - BID / ASK
      - expiry
      - strike
      - option type
    The exact field set depends on your Bloomberg setup.
    """

    @staticmethod
    def fetch_option_chain(*args, **kwargs) -> pd.DataFrame:
        try:
            import blpapi  # noqa: F401
        except Exception as e:
            raise DataSourceError(
                "blpapi is not installed or not configured. "
                "Use Bloomberg CSV export or install/configure Bloomberg API locally."
            ) from e

        raise NotImplementedError(
            "Direct Bloomberg API querying is environment-specific. "
            "Use the provided Bloomberg CSV path in production unless you already have "
            "a house standard blpapi option-chain loader."
        )


class VIXCalculator:
    def __init__(
        self,
        option_chain: pd.DataFrame,
        rate_curve: pd.DataFrame,
        valuation_dt: pd.Timestamp,
        rate_interp_method: str = "spline",
    ) -> None:
        self.option_chain = OptionChainNormalizer.normalize(option_chain)
        self.rate_curve = RateCurve(rate_curve, method=rate_interp_method)
        self.valuation_dt = pd.Timestamp(valuation_dt)

    def calculate(self) -> Dict[str, object]:
        near_expiry, next_expiry = self.select_bracketing_expiries()
        near = self.compute_single_term_variance(near_expiry)
        nxt = self.compute_single_term_variance(next_expiry)

        variance_30d = self.interpolate_30day_variance(
            T1=near.T,
            T2=nxt.T,
            N1=near.N_minutes,
            N2=nxt.N_minutes,
            var1=near.variance,
            var2=nxt.variance,
        )
        vix = 100.0 * math.sqrt(variance_30d)

        return {
            "valuation_dt": str(self.valuation_dt),
            "variance_30d": variance_30d,
            "vix": vix,
            "near_term": asdict(near),
            "next_term": asdict(nxt),
        }

    def select_bracketing_expiries(self) -> Tuple[pd.Timestamp, pd.Timestamp]:
        expiries = (
            self.option_chain[["expiry", "settlement"]]
            .drop_duplicates()
            .sort_values("expiry")
            .reset_index(drop=True)
        )

        infos: List[Tuple[pd.Timestamp, str, int]] = []
        for _, row in expiries.iterrows():
            exp = pd.Timestamp(row["expiry"])
            settlement = str(row["settlement"])
            n_minutes = self.compute_minutes_to_expiry(exp, settlement)
            if n_minutes > 0:
                infos.append((exp, settlement, n_minutes))

        if len(infos) < 2:
            raise ValueError("Need at least two valid future expiries.")

        below = [x for x in infos if x[2] < TARGET_MINUTES]
        above = [x for x in infos if x[2] > TARGET_MINUTES]
        if not below or not above:
            raise ValueError("Could not find expiries bracketing the 30-day target.")

        near = max(below, key=lambda x: x[2])
        nxt = min(above, key=lambda x: x[2])
        return near[0], nxt[0]

    def compute_minutes_to_expiry(self, expiry: pd.Timestamp, settlement: str) -> int:
        settlement = settlement.upper()
        if settlement == "AM":
            expiry_dt = pd.Timestamp.combine(expiry.date(), time(9, 30))
        elif settlement == "PM":
            expiry_dt = pd.Timestamp.combine(expiry.date(), time(16, 0))
        else:
            raise ValueError(f"Unknown settlement type: {settlement}")
        return int((expiry_dt - self.valuation_dt).total_seconds() // 60)

    def compute_single_term_variance(self, expiry: pd.Timestamp) -> TermResult:
        df = self.option_chain[self.option_chain["expiry"] == expiry].copy()
        if df.empty:
            raise ValueError(f"No rows for expiry {expiry}")

        settlement = str(df["settlement"].iloc[0]).upper()
        N_minutes = self.compute_minutes_to_expiry(expiry, settlement)
        T = N_minutes / MINUTES_PER_YEAR
        R = self.rate_curve.get_rate(T * 365.0)

        F, K0 = self.compute_forward_and_k0(df, T, R)
        strip = self.build_otm_strip(df, K0)
        strip = self.compute_delta_k(strip)

        strip["contribution"] = (
            strip["delta_k"] / (strip["strike"] ** 2)
            * math.exp(R * T)
            * strip["QK"]
        )
        contribution_sum = float(strip["contribution"].sum())
        variance = (2.0 / T) * contribution_sum - (1.0 / T) * ((F / K0 - 1.0) ** 2)

        return TermResult(
            expiry=str(pd.Timestamp(expiry).date()),
            settlement=settlement,
            T=float(T),
            N_minutes=int(N_minutes),
            R=float(R),
            F=float(F),
            K0=float(K0),
            variance=float(variance),
            num_strikes=int(len(strip)),
        )

    @staticmethod
    def compute_forward_and_k0(df: pd.DataFrame, T: float, R: float) -> Tuple[float, float]:
        tmp = df.copy()
        tmp["call_mid"] = 0.5 * (tmp["call_bid"] + tmp["call_ask"])
        tmp["put_mid"] = 0.5 * (tmp["put_bid"] + tmp["put_ask"])
        tmp["abs_cp_diff"] = (tmp["call_mid"] - tmp["put_mid"]).abs()

        atm_row = tmp.loc[tmp["abs_cp_diff"].idxmin()]
        k_star = float(atm_row["strike"])
        c_mid = float(atm_row["call_mid"])
        p_mid = float(atm_row["put_mid"])

        F = k_star + math.exp(R * T) * (c_mid - p_mid)

        strikes = np.sort(tmp["strike"].unique())
        candidates = strikes[strikes <= F]
        if len(candidates) == 0:
            raise ValueError("No strike <= F; cannot define K0.")
        K0 = float(candidates.max())
        return F, K0

    @staticmethod
    def build_otm_strip(df: pd.DataFrame, K0: float) -> pd.DataFrame:
        df = df.copy().sort_values("strike")
        df["call_mid"] = 0.5 * (df["call_bid"] + df["call_ask"])
        df["put_mid"] = 0.5 * (df["put_bid"] + df["put_ask"])

        puts = VIXCalculator._select_otm_puts(df, K0)
        calls = VIXCalculator._select_otm_calls(df, K0)
        k0row = VIXCalculator._select_k0_row(df, K0)

        strip = pd.concat([puts, k0row, calls], ignore_index=True)
        strip = strip.sort_values("strike").reset_index(drop=True)
        if len(strip) < 2:
            raise ValueError("OTM strip too short after filtering.")
        return strip

    @staticmethod
    def _select_otm_puts(df: pd.DataFrame, K0: float) -> pd.DataFrame:
        puts = df[df["strike"] < K0].copy().sort_values("strike", ascending=False)
        selected = []
        zero_streak = 0
        for _, row in puts.iterrows():
            bid = float(row["put_bid"])
            if bid == 0:
                zero_streak += 1
                if zero_streak >= 2:
                    break
            else:
                zero_streak = 0
                selected.append(
                    {"strike": float(row["strike"]), "option_side": "put", "QK": float(row["put_mid"])}
                )
        out = pd.DataFrame(selected)
        if not out.empty:
            out = out.sort_values("strike")
        return out

    @staticmethod
    def _select_otm_calls(df: pd.DataFrame, K0: float) -> pd.DataFrame:
        calls = df[df["strike"] > K0].copy().sort_values("strike")
        selected = []
        zero_streak = 0
        for _, row in calls.iterrows():
            bid = float(row["call_bid"])
            if bid == 0:
                zero_streak += 1
                if zero_streak >= 2:
                    break
            else:
                zero_streak = 0
                selected.append(
                    {"strike": float(row["strike"]), "option_side": "call", "QK": float(row["call_mid"])}
                )
        return pd.DataFrame(selected)

    @staticmethod
    def _select_k0_row(df: pd.DataFrame, K0: float) -> pd.DataFrame:
        row = df[df["strike"] == K0]
        if row.empty:
            raise ValueError(f"K0 {K0} not found in chain.")
        row = row.iloc[0]
        qk = 0.5 * (float(row["call_mid"]) + float(row["put_mid"]))
        return pd.DataFrame([{"strike": float(K0), "option_side": "k0_avg", "QK": qk}])

    @staticmethod
    def compute_delta_k(strip: pd.DataFrame) -> pd.DataFrame:
        strip = strip.copy().sort_values("strike").reset_index(drop=True)
        strikes = strip["strike"].to_numpy(dtype=float)
        n = len(strikes)

        delta_k = np.zeros(n)
        for i in range(n):
            if i == 0:
                delta_k[i] = strikes[i + 1] - strikes[i]
            elif i == n - 1:
                delta_k[i] = strikes[i] - strikes[i - 1]
            else:
                delta_k[i] = 0.5 * (strikes[i + 1] - strikes[i - 1])

        strip["delta_k"] = delta_k
        return strip

    @staticmethod
    def interpolate_30day_variance(T1: float, T2: float, N1: int, N2: int, var1: float, var2: float) -> float:
        if not (N1 < TARGET_MINUTES < N2):
            raise ValueError("30-day target not bracketed by near and next expiries.")
        term1 = T1 * var1 * (N2 - TARGET_MINUTES) / (N2 - N1)
        term2 = T2 * var2 * (TARGET_MINUTES - N1) / (N2 - N1)
        return float((term1 + term2) * (MINUTES_PER_YEAR / TARGET_MINUTES))


def load_rate_curve_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if not {"days", "rate"}.issubset(set(df.columns)):
        raise ValueError("Rate curve CSV must contain columns: days, rate")
    return df[["days", "rate"]].copy()


def save_result_json(result: Dict[str, object], out_path: str | Path) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Industrial-grade VIX calculator with Yahoo/Bloomberg/CSV adapters.")
    p.add_argument("--source", required=True, choices=["yahoo", "bloomberg_csv", "local_csv", "blpapi"])
    p.add_argument("--ticker", help="Ticker for Yahoo source, e.g. AAPL")
    p.add_argument("--option-csv", help="Path to normalized or long-format option chain CSV")
    p.add_argument("--rate-csv", required=True, help="Path to rate curve CSV with columns days, rate")
    p.add_argument("--valuation-dt", required=True, help="Valuation datetime, e.g. 2025-04-02 10:30:00")
    p.add_argument("--default-settlement", default="PM", choices=["AM", "PM"])
    p.add_argument("--rate-interp", default="spline", choices=["spline", "linear"])
    p.add_argument("--out-json", default="vix_result.json")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    valuation_dt = pd.Timestamp(args.valuation_dt)
    rate_curve = load_rate_curve_csv(args.rate_csv)

    if args.source == "yahoo":
        if not args.ticker:
            raise ValueError("--ticker is required when --source yahoo")
        option_chain = YahooAdapter.fetch_option_chain(
            ticker=args.ticker,
            valuation_dt=valuation_dt,
            default_settlement=args.default_settlement,
        )
    elif args.source in {"bloomberg_csv", "local_csv"}:
        if not args.option_csv:
            raise ValueError("--option-csv is required for CSV sources")
        option_chain = BloombergCsvAdapter.fetch_option_chain(
            path=args.option_csv,
            default_settlement=args.default_settlement,
        )
    elif args.source == "blpapi":
        option_chain = BloombergBlpapiAdapter.fetch_option_chain()
    else:
        raise ValueError(f"Unsupported source: {args.source}")

    calc = VIXCalculator(
        option_chain=option_chain,
        rate_curve=rate_curve,
        valuation_dt=valuation_dt,
        rate_interp_method=args.rate_interp,
    )
    result = calc.calculate()

    LOG.info("Computed VIX = %.6f", result["vix"])
    LOG.info("Near-term: %s", result["near_term"])
    LOG.info("Next-term: %s", result["next_term"])

    save_result_json(result, args.out_json)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
