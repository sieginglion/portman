import json
import os
import pickle
import re
from functools import wraps
from inspect import iscoroutinefunction
from pathlib import Path
from typing import Literal

import arrow
import dotenv
import httpx as h
import numba as nb
import numpy as np
import pandas as pd
from arrow.arrow import Arrow
from diskcache import Cache
from numpy import float64 as f8
from numpy.typing import NDArray as Array

dotenv.load_dotenv()

FMP_API_KEY = os.environ["FMP_API_KEY"]
FINMIND_API_KEY = os.environ["FINMIND_API_KEY"]
FINNHUB_API_KEY = os.environ["FINNHUB_API_KEY"]
ENABLE_MASSIVE_FUNDAMENTALS = (
    os.getenv("ENABLE_MASSIVE_FUNDAMENTALS", "true").lower() == "true"
)
ENABLE_EODHD_FUNDAMENTALS = (
    os.getenv("ENABLE_EODHD_FUNDAMENTALS", "true").lower() == "true"
)
MASSIVE_API_KEY = os.environ["MASSIVE_API_KEY"] if ENABLE_MASSIVE_FUNDAMENTALS else ""
EODHD_API_KEY = os.environ["EODHD_API_KEY"] if ENABLE_EODHD_FUNDAMENTALS else ""
TIINGO_API_KEY = os.getenv("TIINGO_API_KEY", "")
ENABLE_TIINGO_FUNDAMENTALS = (
    os.getenv("ENABLE_TIINGO_FUNDAMENTALS", "").lower() == "true"
)
SIMFIN_API_KEY = os.getenv("SIMFIN_API_KEY", "")
ENABLE_SIMFIN_FUNDAMENTALS = os.getenv(
    "ENABLE_SIMFIN_FUNDAMENTALS", "true"
).lower() == "true" and bool(SIMFIN_API_KEY)
ENABLE_SEC_REFERENCE = os.getenv("ENABLE_SEC_REFERENCE", "true").lower() == "true"
ENABLE_XPS_DIAGNOSTICS = os.getenv("ENABLE_XPS_DIAGNOSTICS", "").lower() == "true"
MARKET_TO_TIMEZONE = {
    "c": "UTC",
    "j": "Asia/Tokyo",
    "t": "Asia/Taipei",
    "u": "America/New_York",
}

CACHE = "ON_TWSE.pkl"
URL = "https://isin.twse.com.tw/isin/C_public.jsp?strMode=2"

cache = Cache(Path().resolve() / ".cache")

if os.path.isfile(CACHE):
    with open(CACHE, "rb") as f:
        ON_TWSE = pickle.load(f)
else:
    df = pd.read_html(h.get(URL, verify=False).text)[0]
    ON_TWSE = {
        r.iloc[0].split("\u3000", 1)[0]
        for _, r in df.iterrows()
        if r.iloc[5] == "ESVUFR"
    }
    with open(CACHE, "wb") as f:
        pickle.dump(ON_TWSE, f)


def to_date(time: Arrow | int | str, timezone: str = ""):
    if not isinstance(time, Arrow):
        time = arrow.get(time)
    if timezone:
        time = time.to(timezone)
    return time.format("YYYY-MM-DD")


def gen_dates(start: Arrow, end: Arrow):
    return map(to_date, Arrow.range("day", start, end))


def add_suffix(market: Literal["j", "t", "u"], symbol: str):
    return (
        symbol
        + {
            "j": ".T",
            "t": ".TW" if symbol in ON_TWSE else ".TWO",
            "u": "",
        }[market]
    )


def cached(ttl):
    def decorator(f):
        if iscoroutinefunction(f):

            @wraps(f)
            async def async_wrapper(*args, **kwargs):
                k = (f.__module__, f.__qualname__, args, tuple(sorted(kwargs.items())))
                if k in cache:
                    return cache[k]
                v = await f(*args, **kwargs)
                cache.set(k, v, ttl)
                return v

            return async_wrapper

        @wraps(f)
        def sync_wrapper(*args, **kwargs):
            k = (f.__module__, f.__qualname__, args, tuple(sorted(kwargs.items())))
            if k in cache:
                return cache[k]
            v = f(*args, **kwargs)
            cache.set(k, v, ttl)
            return v

        return sync_wrapper

    return decorator


@cached(43200)
async def cached_get(
    url: str,
    params: dict | None = None,
    *,
    headers: dict[str, str] | None = None,
) -> str:
    async with h.AsyncClient(headers=headers, timeout=30) as client:
        response = await client.get(url, params=params)
    response.raise_for_status()
    return response.text


async def get_today_dividend(market: Literal["j", "t", "u"], symbol: str):
    today = to_date(arrow.now(MARKET_TO_TIMEZONE[market]))
    if market == "t":
        text = await cached_get(
            "https://www.twse.com.tw/rwd/zh/exRight/TWT48U?response=json"
        )
        for e in json.loads(text)["data"]:
            y, m, d = map(int, re.findall("\\d+", e[0]))
            if to_date(Arrow(y + 1911, m, d)) == today and e[1] == symbol:
                return float(e[7])
    else:
        text = await cached_get(
            "https://financialmodelingprep.com/api/v3/stock_dividend_calendar",
            {
                "apikey": FMP_API_KEY,
                "from": today,
                "to": today,
            },
        )
        suffixed_symbol = add_suffix(market, symbol)
        for e in json.loads(text):
            if e["date"] == today and e["symbol"] == suffixed_symbol:
                return e["dividend"]
    return 0.0


def get_sorted_values(D: dict[str, float]):
    return np.array([e[1] for e in sorted(D.items(), key=lambda x: x[0])])


@nb.njit
def break_limit(prices: Array[f8]):
    L = np.abs((prices[1:] - prices[:-1]) / prices[:-1]) > 0.095
    s = 0
    for i, is_limited in enumerate(L):
        if not s and is_limited:
            s = i + 1
        elif s and not is_limited:
            prices[s : i + 1] = prices[i + 1]
            s = 0
    if s:
        prices[s:] = prices[-1]
    return prices


class UnavailableHistoryError(ValueError):
    """The requested financial history is incomplete or too short."""


@nb.njit
def post_process(prices: Array[f8], n: int, limited: bool = False):
    prices = np.trim_zeros(prices, "f")
    if len(prices) < n:
        raise UnavailableHistoryError(
            f"need {n} days of price history, found {len(prices)}"
        )
    for i in range(1, len(prices)):
        if not prices[i]:
            prices[i] = prices[i - 1]
    assert np.all(np.abs(np.log(prices[1:] / prices[:-1])) < np.log(2))
    if limited:
        prices = break_limit(prices)
    return prices[-n:]


PRICE_CACHE_TTL = 43200


async def get_price_series(
    market: Literal["c", "j", "t", "u"],
    symbol: str,
    n: int,
    to_usd: bool,
    adjust_dividends: bool = True,
):
    cache_key = (__name__, "get_price_series", market, symbol, to_usd, adjust_dividends)
    cached_prices = cache.get(cache_key)
    if cached_prices is not None and len(cached_prices) >= n:
        return cached_prices.iloc[-n:]

    from . import crypto, stock

    prices = await (
        crypto.get_price_series(symbol, n)
        if market == "c"
        else stock.get_price_series(
            market, symbol, n, to_usd, adjust_dividends=adjust_dividends
        )
    )
    cache.set(cache_key, prices, PRICE_CACHE_TTL)
    return prices


async def get_prices(
    market: Literal["c", "j", "t", "u"],
    symbol: str,
    n: int,
    to_usd: bool,
):
    return (await get_price_series(market, symbol, n, to_usd)).to_numpy()
