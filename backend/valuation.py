import asyncio
import json
import math
import os
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from datetime import date
from itertools import combinations
from typing import Literal, TypeGuard

import numpy as np
import pandas as pd
from httpx import HTTPError, HTTPStatusError
from loguru import logger

from . import shared
from .shared import (
    EODHD_API_KEY,
    FINMIND_API_KEY,
    FINNHUB_API_KEY,
    FMP_API_KEY,
    MASSIVE_API_KEY,
    SIMFIN_API_KEY,
    TIINGO_API_KEY,
    add_suffix,
)
from .shared import UnavailableHistoryError as UnavailableHistoryError

MONTHS_PER_YEAR = 12
QUARTERS_PER_YEAR = 4

# Extra history to cover the first price date: months for crypto, quarters for stocks.
PRICE_COVERAGE_PADDING = 1
# Extra quarters in provider request start dates to allow for reporting delay.
START_DATE_PADDING = 1
# Extra provider history when the newest US quarter lacks consensus.
US_LATEST_PADDING = 1
SOURCE_DIFF_THRESHOLD = 0.065
# SimFin can round fiscal period ends to calendar month ends: QCOM's 2024-06-23
# quarter appears as 2024-06-30 with identical revenue. Allow less than 30 days so
# these rows align instead of creating extra quarters with only one source.
MAX_DATE_MATCH_DIFFERENCE_DAYS = 30
EPS_ABS_TOLERANCE = 0.02
FINNHUB_MILLION_SCALE = 1_000_000

# A provider row can also contain metadata such as CIK and fiscal quarter.
type IncomeStatementRow = dict[str, object]
type SourceIncomeStatementRows = dict[str, IncomeStatementRow]
type IncomeStatementSources = dict[str, SourceIncomeStatementRows]
type IncomeStatementFetcher = Callable[[str, int], Awaitable[SourceIncomeStatementRows]]

type XpsValue = int | float | None
type SourceFieldValues = dict[str, XpsValue]
type SecQ4ValueKind = Literal["flow", "average"]
type SecFiscalQuarter = Literal["Q1", "Q2", "Q3", "Q4"]


@dataclass(frozen=True)
class SourcePeriod:
    """A provider row and the period-end date it reported."""

    date: str
    row: IncomeStatementRow


@dataclass
class AlignedQuarter:
    """Aligned field values plus source-period metadata for SEC lookup."""

    fields: dict[str, SourceFieldValues] = field(default_factory=dict)
    source_periods: dict[str, list[SourcePeriod]] = field(default_factory=dict)


@dataclass(frozen=True)
class SecFieldSpec:
    concept: str
    unit: str
    q4_value_kind: SecQ4ValueKind


@dataclass(frozen=True)
class SecQuarterMetadata:
    date: str
    period: SecFiscalQuarter


type AlignedQuarters = dict[str, AlignedQuarter]
type ResolvedQuarter = dict[str, XpsValue]
type ResolvedQuarters = dict[str, ResolvedQuarter]
type ResolvedXpsQuarters = dict[str, ResolvedQuarters]
type XpsSeries = dict[str, pd.Series]


@dataclass(frozen=True)
class Consensus:
    value: float
    sources: tuple[str, ...]


@dataclass(frozen=True)
class USIncomeStatementSource:
    name: str
    label: str
    enabled: bool
    fetcher: IncomeStatementFetcher


US_INCOME_STATEMENT_SOURCES = (
    USIncomeStatementSource(
        "fmp",
        "FMP",
        True,
        lambda symbol, periods: fetch_fmp_income_statements("u", symbol, periods),
    ),
    USIncomeStatementSource(
        "massive",
        "Massive",
        shared.ENABLE_MASSIVE_FUNDAMENTALS,
        lambda symbol, periods: fetch_massive_income_statements(symbol, periods),
    ),
    USIncomeStatementSource(
        "eodhd",
        "EODHD",
        shared.ENABLE_EODHD_FUNDAMENTALS,
        lambda symbol, periods: fetch_eodhd_income_statements(symbol, periods),
    ),
    USIncomeStatementSource(
        "finnhub",
        "Finnhub",
        True,
        lambda symbol, periods: fetch_finnhub_income_statements(symbol, periods),
    ),
    USIncomeStatementSource(
        "tiingo",
        "Tiingo",
        shared.ENABLE_TIINGO_FUNDAMENTALS,
        lambda symbol, periods: fetch_tiingo_income_statements(symbol, periods),
    ),
    USIncomeStatementSource(
        "simfin",
        "SimFin",
        shared.ENABLE_SIMFIN_FUNDAMENTALS,
        lambda symbol, periods: fetch_simfin_income_statements(symbol, periods),
    ),
)
ENABLED_US_INCOME_STATEMENT_SOURCES = tuple(
    source for source in US_INCOME_STATEMENT_SOURCES if source.enabled
)
SOURCE_LABELS = {
    **{source.name: source.label for source in US_INCOME_STATEMENT_SOURCES},
    "sec": "SEC",
}
SEC_REFERENCE_SOURCES = ("sec",)


def us_income_statement_source_order(
    include_sec: bool = False,
) -> tuple[str, ...]:
    names = tuple(source.name for source in ENABLED_US_INCOME_STATEMENT_SOURCES)
    return (*names, *SEC_REFERENCE_SOURCES) if include_sec else names


# Bank revenue includes interest income before funding costs. Interest expense
# stays outside the RPS numerator, matching FMP and Massive's gross convention.
BASE_XPS_FIELDS = ("revenue", "weightedAverageShsOutDil")
EPS_XPS_FIELD = "epsDiluted"
ALL_XPS_FIELDS = (*BASE_XPS_FIELDS, EPS_XPS_FIELD)
XPS_COLUMNS = ("rps", "eps")
XPS_FIELD_GROUPS = {"rps": BASE_XPS_FIELDS, "eps": (EPS_XPS_FIELD,)}
GROWTH_FIELD_GROUPS: dict[str, tuple[str, ...]] = {
    "revenue": ("revenue",),
    "eps": (EPS_XPS_FIELD,),
}


def xps_field_map(shares_field: str, eps_field: str) -> dict[str, str]:
    return {
        "revenue": "revenue",
        "weightedAverageShsOutDil": shares_field,
        EPS_XPS_FIELD: eps_field,
    }


def new_xps_quarter_counts() -> dict[str, dict[str, int]]:
    return {
        field: {source: 0 for source in us_income_statement_source_order()}
        for field in ALL_XPS_FIELDS
    }


def new_xps_consensus_pair_counts() -> dict[str, dict[str, int]]:
    source_names = us_income_statement_source_order()
    return {
        field: {
            f"{left}:{right}": 0
            for index, left in enumerate(source_names)
            for right in source_names[index + 1 :]
        }
        for field in ALL_XPS_FIELDS
    }


@dataclass
class XpsDiagnostics:
    seen: set[tuple[str, str]]
    coverage: dict[str, dict[str, int]]
    agreement: dict[str, dict[str, int]]


def new_xps_diagnostics() -> XpsDiagnostics:
    return XpsDiagnostics(
        seen=set(),
        coverage=new_xps_quarter_counts(),
        agreement=new_xps_consensus_pair_counts(),
    )


# Diagnostics are intentionally process-local. Restarting the backend starts a new
# screener run with clean counts. SEC is a reference source, not a peer
# provider, so it is excluded.
_xps_diagnostics = new_xps_diagnostics()
SEC_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/147.0.0.0 Safari/537.36"
)
SEC_COMPANY_CONCEPT_URL = (
    "https://data.sec.gov/api/xbrl/companyconcept/CIK{}/us-gaap/{}.json"
)
FINMIND_API_URL = "https://api.finmindtrade.com/api/v4/data"
TOKEN_TERMINAL_FINANCIAL_STATEMENT_URL = (
    "https://api-internal.tokenterminal.com/trpc/projects.getFinancialStatement"
)
# The Token Terminal bearer token is copied from tt.sh. The short-lived browser
# session JWT is read from .env so it can be refreshed locally.
TOKEN_TERMINAL_AUTHORIZATION = "Bearer c0e5035a-64f6-4d2c-b5f6-ac1d1cb3da2f"
TOKEN_TERMINAL_PROJECT_SLUGS: dict[str, str] = json.loads(
    os.getenv("TOKEN_TERMINAL_PROJECT_SLUGS", '{"UNI":"uniswap"}')
)
TOKEN_TERMINAL_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/151.0.0.0 Safari/537.36"
)
EODHD_FUNDAMENTALS_URL = "https://eodhd.com/api/v1.1/fundamentals/{}"
TIINGO_FUNDAMENTALS_STATEMENTS_URL = (
    "https://api.tiingo.com/tiingo/fundamentals/{}/statements"
)
SIMFIN_STATEMENTS_URL = "https://prod.simfin.com/api/v3/companies/statements/verbose"
SIMFIN_WEIGHTED_SHARES_URL = (
    "https://prod.simfin.com/api/v3/companies/weighted-shares-outstanding"
)
FINMIND_TAIWAN_SHARE_PAR_VALUE = 10
SEC_DEDUPE_COLS = ["filed", "val", "start", "end"]
SEC_ALLOWED_FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A"}
SEC_METADATA_SOURCES = ("fmp", "massive")
# Revenue concepts differ by filer. Prefer the contract-revenue fact and use the
# generic revenues fact only when the preferred concept is unavailable.
# TODO: Use companyfacts to discover alternative tags when companyconcept lacks
# a field; retain targeted companyconcept requests for routine fetching because
# companyfacts includes all available standard concepts and their full histories.
SEC_FIELD_SPECS = {
    "revenue": (
        SecFieldSpec(
            concept="RevenueFromContractWithCustomerExcludingAssessedTax",
            unit="USD",
            q4_value_kind="flow",
        ),
        SecFieldSpec(
            concept="Revenues",
            unit="USD",
            q4_value_kind="flow",
        ),
    ),
    "weightedAverageShsOutDil": (
        SecFieldSpec(
            concept="WeightedAverageNumberOfDilutedSharesOutstanding",
            unit="shares",
            q4_value_kind="average",
        ),
    ),
    EPS_XPS_FIELD: (
        SecFieldSpec(
            concept="EarningsPerShareDiluted",
            unit="USD/shares",
            q4_value_kind="flow",
        ),
    ),
}


def empty_sec_rows() -> pd.DataFrame:
    return pd.DataFrame(columns=pd.Index(SEC_DEDUPE_COLS))


def source_log_diff(lhs: int | float, rhs: int | float) -> float:
    lhs = float(lhs)
    rhs = float(rhs)
    if not (math.isfinite(lhs) and math.isfinite(rhs)):
        return math.inf
    if lhs == rhs:
        return 0.0
    if lhs == 0 or rhs == 0:
        return math.inf
    if (lhs < 0) != (rhs < 0):
        return math.inf
    return abs(math.log(abs(lhs)) - math.log(abs(rhs)))


def has_source_field_value(value: XpsValue) -> TypeGuard[int | float]:
    return value is not None and not pd.isna(value) and math.isfinite(value)


def record_xps_diagnostics(
    symbol: str,
    aligned_quarters: AlignedQuarters,
) -> None:
    """Record provider field-quarter counts and pairwise consensus."""
    diagnostics = _xps_diagnostics
    for quarter, data in aligned_quarters.items():
        key = (symbol, quarter)
        if key in diagnostics.seen:
            continue

        peer_values_by_field = {
            field_name: usable_source_values(
                data.fields.get(field_name, {}), include_sec=False
            )
            for field_name in ALL_XPS_FIELDS
        }
        if not any(peer_values_by_field.values()):
            continue

        diagnostics.seen.add(key)
        for field_name in ALL_XPS_FIELDS:
            counts = diagnostics.coverage[field_name]
            peer_values = peer_values_by_field[field_name]
            for source, _ in peer_values:
                counts[source] += 1

            pair_counts = diagnostics.agreement[field_name]
            for (left_source, left_value), (right_source, right_value) in combinations(
                peer_values, 2
            ):
                if field_has_consensus(field_name, left_value, right_value):
                    pair_counts[f"{left_source}:{right_source}"] += 1


def get_xps_diagnostics() -> dict:
    """Return provider coverage and pairwise-agreement counts."""
    return {
        "total_quarters": len(_xps_diagnostics.seen),
        "coverage": _xps_diagnostics.coverage,
        "agreement": _xps_diagnostics.agreement,
    }


def select_closest_date_key(target_date: str, date_keys: list[str]) -> str | None:
    target_ts = pd.Timestamp(target_date)
    matches = []
    for date_key in date_keys:
        delta_days = abs((pd.Timestamp(date_key) - target_ts).days)
        if delta_days >= MAX_DATE_MATCH_DIFFERENCE_DAYS:
            continue
        matches.append((delta_days, date_key))

    if not matches:
        return None

    matches.sort()
    return matches[0][1]


def align_source_rows(
    aligned_quarters: AlignedQuarters,
    source_name: str,
    source_rows: SourceIncomeStatementRows,
) -> None:
    for source_date, row in sorted(source_rows.items()):
        quarter_key = select_closest_date_key(source_date, list(aligned_quarters))
        if quarter_key is None:
            quarter_key = source_date
            aligned_quarters[quarter_key] = AlignedQuarter()
        quarter = aligned_quarters[quarter_key]
        # Retain every matching row: SEC metadata uses the first one, while CIK
        # lookup may need a later row with a usable CIK.
        quarter.source_periods.setdefault(source_name, []).append(
            SourcePeriod(date=source_date, row=row)
        )
        for field_name in ALL_XPS_FIELDS:
            if field_name not in row:
                continue
            value = row[field_name]
            if not isinstance(value, (int, float)) and value is not None:
                continue
            quarter.fields.setdefault(field_name, {})[source_name] = value


def sanitize_source_field_value(
    field: str, value: int | float | None
) -> int | float | None:
    if value is None or pd.isna(value):
        return None
    if field in BASE_XPS_FIELDS and value <= 0:
        return None
    return value


def normalize_source_row(
    row: dict,
    field_map: dict[str, str],
    *,
    base_field_scale: int | float = 1,
) -> dict[str, int | float | None]:
    normalized_row = {}
    for field_name, source_field in field_map.items():
        value = row.get(source_field)
        if value is not None and field_name in BASE_XPS_FIELDS:
            value *= base_field_scale
        normalized_row[field_name] = sanitize_source_field_value(field_name, value)
    return normalized_row


def normalize_income_statement_rows(
    rows: list[dict],
    *,
    field_map: dict[str, str],
    date_field: str,
    metadata_fields: dict[str, str] | None = None,
    base_field_scale: int | float = 1,
) -> dict[str, dict]:
    normalized_rows = {}
    for row in rows:
        date = parse_timestamp(row.get(date_field))
        if date is None:
            continue

        normalized_row = normalize_source_row(
            row,
            field_map,
            base_field_scale=base_field_scale,
        )
        normalized_row.update(
            {
                output_field: row.get(source_field)
                for output_field, source_field in (metadata_fields or {}).items()
            }
        )
        normalized_rows[date_str(date)] = normalized_row
    return normalized_rows


def to_source_number(value: object) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, str):
        if value.strip() == "":
            return None
    elif not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number.is_integer() else number


def bank_gross_revenue(
    interest_income: object,
    noninterest_income: object,
    *,
    net_revenue: object = None,
    interest_expense: object = None,
) -> int | float | None:
    """Use gross bank income, or add funding costs back to net revenue."""
    interest = to_source_number(interest_income)
    noninterest = to_source_number(noninterest_income)
    net = to_source_number(net_revenue)
    expense = to_source_number(interest_expense)
    if has_source_field_value(interest) and has_source_field_value(noninterest):
        revenue = interest + noninterest
    elif has_source_field_value(net) and has_source_field_value(expense):
        # Providers represent expense as either a positive cost or a negative flow.
        revenue = net + abs(expense)
    else:
        return None
    return (
        sanitize_source_field_value("revenue", revenue)
        if has_source_field_value(revenue)
        else None
    )


def parse_timestamp(value: object) -> pd.Timestamp | None:
    if not isinstance(value, (str, int, float, date)):
        return None
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return timestamp if isinstance(timestamp, pd.Timestamp) else None


def select_eodhd_balance_sheet_row(
    income_date: str, balance_sheet: dict[str, dict]
) -> dict | None:
    row = balance_sheet.get(income_date)
    if isinstance(row, dict):
        return row

    aligned_date = select_closest_date_key(income_date, list(balance_sheet))
    if aligned_date is None:
        return None
    row = balance_sheet.get(aligned_date)
    return row if isinstance(row, dict) else None


def quarterly_start_date(
    market: Literal["t", "u"],
    periods: int,
    quarter_padding: int,
) -> str:
    start = pd.Timestamp.now(
        tz=shared.MARKET_TO_TIMEZONE[market]
    ).normalize() - pd.DateOffset(months=3 * (periods + quarter_padding))
    return date_str(start)


def token_terminal_headers(slug: str) -> dict[str, str]:
    jwt = os.getenv("TOKEN_TERMINAL_JWT")
    cookie = os.getenv("TOKEN_TERMINAL_COOKIE")
    if not jwt:
        raise ValueError("Token Terminal credentials missing: set TOKEN_TERMINAL_JWT")
    headers = {
        "accept": "*/*",
        "accept-language": "en-US,en;q=0.9",
        "authorization": TOKEN_TERMINAL_AUTHORIZATION,
        "cache-control": "no-cache",
        "content-type": "application/json",
        "origin": "https://tokenterminal.com",
        "pragma": "no-cache",
        "priority": "u=1, i",
        "referer": (
            f"https://tokenterminal.com/explorer/projects/{slug}/financial-statement"
        ),
        "sec-ch-ua": '"Not=A?Brand";v="99", "Google Chrome";v="151", '
        '"Chromium";v="151"',
        "sec-ch-ua-mobile": "?0",
        "sec-ch-ua-platform": '"macOS"',
        "sec-fetch-dest": "empty",
        "sec-fetch-mode": "cors",
        "sec-fetch-site": "same-site",
        "user-agent": TOKEN_TERMINAL_USER_AGENT,
        "x-app-path": f"/explorer/projects/{slug}/financial-statement",
        "x-tt-terminal-jwt": jwt,
    }
    if cookie:
        headers["cookie"] = cookie
    return headers


async def fetch_token_terminal_financial_statement(symbol: str) -> list[dict]:
    """Fetch the monthly Token Terminal income-statement metrics for a token."""
    try:
        slug = TOKEN_TERMINAL_PROJECT_SLUGS[symbol.upper()]
    except KeyError as error:
        raise ValueError(
            f"Token Terminal project mapping missing for {symbol}"
        ) from error
    params = {
        "batch": "1",
        "input": json.dumps(
            {
                "0": {"project_slug": slug, "granularity": "month"},
            },
            separators=(",", ":"),
        ),
    }
    text = await shared.cached_get(
        TOKEN_TERMINAL_FINANCIAL_STATEMENT_URL,
        params,
        headers=token_terminal_headers(slug),
    )
    payload = json.loads(text)
    try:
        rows = payload[0]["result"]["data"]
    except (IndexError, KeyError, TypeError) as error:
        raise ValueError(
            "Token Terminal financial-statement response is malformed"
        ) from error
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Token Terminal financial-statement response has invalid rows")
    return rows


def build_token_terminal_xps_frame(
    rows: list[dict],
    periods: int,
    *,
    total_revenue: bool = False,
) -> pd.DataFrame:
    """Map monthly fees and earnings to total revenue or per-token inputs."""
    columns = ("revenue", "eps") if total_revenue else XPS_COLUMNS
    metric_map = {"fees": columns[0], "earnings": "eps"}
    tracked_metrics = [*metric_map, "token_supply_circulating"]
    frame = pd.DataFrame(rows)
    required_columns = {"timestamp", "metric_id", "value"}
    if not required_columns.issubset(frame.columns):
        return pd.DataFrame(columns=columns, dtype=float)

    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
    frame["timestamp"] = frame["timestamp"].dt.tz_localize(None)
    frame = frame.dropna(subset=["timestamp"])
    frame = frame.loc[frame["metric_id"].isin(tracked_metrics)]
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.loc[np.isfinite(frame["value"])]
    frame = frame.pivot_table(
        index="timestamp",
        columns="metric_id",
        values="value",
        aggfunc="last",
    ).sort_index()

    incomplete_month_start = (
        pd.Timestamp.now(tz="UTC").normalize().replace(day=1).tz_localize(None)
    )
    frame = frame.loc[frame.index < incomplete_month_start].tail(periods)
    if frame.empty:
        return pd.DataFrame(columns=columns, dtype=float)
    expected_dates = pd.date_range(end=frame.index[-1], periods=periods, freq="MS")
    frame = frame.reindex(expected_dates)
    supply = frame.get("token_supply_circulating", pd.Series(np.nan, index=frame.index))
    supply = supply.where(supply > 0)
    result = frame.reindex(columns=metric_map).div(supply, axis=0)
    result = result.rename(columns=metric_map).reindex(columns=columns)
    if total_revenue:
        result["revenue"] = frame.reindex(columns=["fees"])["fees"]
    result.index += pd.DateOffset(months=1)
    return result


async def fetch_token_terminal_monthly_xps(
    symbol: str, periods: int, *, total_revenue: bool = False
) -> XpsSeries:
    input_periods = periods + (MONTHS_PER_YEAR - 1)
    inputs = build_token_terminal_xps_frame(
        await fetch_token_terminal_financial_statement(symbol),
        input_periods,
        total_revenue=total_revenue,
    )
    return complete_and_roll_xps(
        {str(column): values for column, values in inputs.items()}, MONTHS_PER_YEAR
    )


def pivot_finmind_taiwan_rows(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["date", "type", "value"])
    return df.pivot_table(
        index="date",
        columns="type",
        values="value",
        aggfunc="last",
        sort=False,
    )


def fill_finmind_missing_ordinary_shares(shares: pd.Series) -> pd.Series:
    """Interpolate isolated interior share gaps; leave other gaps missing."""
    shares = shares.where(np.isfinite(shares) & (shares > 0))
    previous = shares.shift()
    following = shares.shift(-1)
    isolated_gaps = shares.isna() & previous.notna() & following.notna()
    patched_shares = shares.where(~isolated_gaps, (previous + following) / 2)
    for missing_index in np.flatnonzero(isolated_gaps.to_numpy()):
        logger.warning(
            "!!! PATCHING FINMIND OrdinaryShare gap: date={} method={} patched_value={} !!!",
            shares.index[missing_index],
            "linear interpolation",
            patched_shares.iloc[missing_index],
        )
    return patched_shares


def normalize_finmind_taiwan_income_statement_rows(
    financial_statement_rows: list[dict],
    balance_sheet_rows: list[dict],
) -> dict[str, SourceFieldValues]:
    financial_statement = pivot_finmind_taiwan_rows(financial_statement_rows)
    if financial_statement.empty:
        return {}

    balance_sheet = pivot_finmind_taiwan_rows(balance_sheet_rows)
    df = (
        financial_statement.reindex(columns=["Revenue", "EPS"])
        .join(balance_sheet.reindex(columns=["OrdinaryShare"]), how="left")
        .sort_index()
    )
    df["OrdinaryShare"] = fill_finmind_missing_ordinary_shares(df["OrdinaryShare"])
    df["OrdinaryShare"] /= FINMIND_TAIWAN_SHARE_PAR_VALUE
    return normalize_income_statement_rows(
        df.reset_index().to_dict("records"),
        field_map={
            "revenue": "Revenue",
            "weightedAverageShsOutDil": "OrdinaryShare",
            EPS_XPS_FIELD: "EPS",
        },
        date_field="date",
    )


async def fetch_finmind_taiwan_rows(
    dataset: str, symbol: str, start_date: str
) -> list[dict]:
    text = await shared.cached_get(
        FINMIND_API_URL,
        {
            "dataset": dataset,
            "data_id": symbol,
            "start_date": start_date,
        },
        headers={"Authorization": f"Bearer {FINMIND_API_KEY}"},
    )
    return json.loads(text).get("data", [])


async def fetch_finmind_taiwan_income_statements(
    symbol: str,
    periods: int,
) -> dict[str, dict]:
    start_date = quarterly_start_date(
        "t",
        periods,
        START_DATE_PADDING,
    )
    financial_statement_rows, balance_sheet_rows = await asyncio.gather(
        fetch_finmind_taiwan_rows("TaiwanStockFinancialStatements", symbol, start_date),
        fetch_finmind_taiwan_rows("TaiwanStockBalanceSheet", symbol, start_date),
    )
    rows = normalize_finmind_taiwan_income_statement_rows(
        financial_statement_rows,
        balance_sheet_rows,
    )
    return select_latest_required_quarters(rows, periods, symbol=symbol)


def build_aligned_source_quarters(
    source_rows: IncomeStatementSources,
) -> AlignedQuarters:
    aligned_quarters = {}
    for source_name in us_income_statement_source_order():
        align_source_rows(
            aligned_quarters, source_name, source_rows.get(source_name, {})
        )
    is_bank = any(
        period.row.get("is_bank") is True
        for quarter in aligned_quarters.values()
        for periods in quarter.source_periods.values()
        for period in periods
    )
    for quarter in aligned_quarters.values():
        normalize_bank_quarter_revenues(quarter, is_bank=is_bank)
    return dict(sorted(aligned_quarters.items()))


def normalize_bank_quarter_revenues(quarter: AlignedQuarter, *, is_bank: bool) -> None:
    """Convert Tiingo's bank net revenue only when its funding cost is usable."""
    if not is_bank or "tiingo" not in quarter.source_periods:
        return
    tiingo_row = quarter.source_periods["tiingo"][-1].row
    expense = to_source_number(tiingo_row.get("interestExpense"))
    # Tiingo returns zero for JPM's already-netted funding expense. Treat a zero
    # as unavailable here rather than allowing net revenue into gross consensus.
    revenue = (
        bank_gross_revenue(
            None,
            None,
            net_revenue=tiingo_row.get("revenue"),
            interest_expense=expense,
        )
        if has_source_field_value(expense) and expense != 0
        else None
    )
    quarter.fields.setdefault("revenue", {})["tiingo"] = revenue


def select_latest_required_quarters[T](
    quarters: dict[str, T],
    periods: int,
    *,
    symbol: str | None = None,
    quarter_label: str = "quarters",
) -> dict[str, T]:
    selected = dict(sorted(quarters.items())[-periods:])
    if len(selected) != periods:
        subject = f" for {symbol}" if symbol is not None else ""
        raise shared.UnavailableHistoryError(
            f"need {periods} {quarter_label}, found {len(selected)}{subject}; "
            f"available={sorted(quarters)}"
        )
    return selected


def split_xps_quarters(
    quarters: ResolvedQuarters,
    *,
    field_groups: dict[str, tuple[str, ...]] | None = None,
) -> ResolvedXpsQuarters:
    """Separate normalized provider fields into independent metric histories."""
    return {
        column: {
            date: {field: row.get(field) for field in fields}
            for date, row in quarters.items()
        }
        for column, fields in (
            XPS_FIELD_GROUPS if field_groups is None else field_groups
        ).items()
    }


def date_str(date: pd.Timestamp) -> str:
    return date.strftime("%Y-%m-%d")


def format_sec_cik(cik: object) -> str | None:
    if cik is None:
        return None
    if isinstance(cik, float) and cik.is_integer():
        cik = int(cik)
    digits = "".join(ch for ch in str(cik) if ch.isdigit())
    if not digits:
        return None
    return digits.zfill(10)


def normalize_fiscal_quarter(value: object) -> SecFiscalQuarter | None:
    if isinstance(value, str):
        value = value.upper().removeprefix("Q")
    match value:
        case 1 | "1":
            return "Q1"
        case 2 | "2":
            return "Q2"
        case 3 | "3":
            return "Q3"
        case 4 | "4":
            return "Q4"
    return None


def dedupe_sec_rows(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty or "form" not in df:
        return empty_sec_rows()
    df = df.loc[df["form"].isin(SEC_ALLOWED_FORMS)].copy()
    if df.empty:
        logger.warning("SEC reference lookup skipped; no supported forms found")
        return empty_sec_rows()
    missing_columns = [column for column in SEC_DEDUPE_COLS if column not in df]
    if missing_columns:
        logger.warning(
            "SEC reference lookup skipped; missing expected columns {}",
            missing_columns,
        )
        return empty_sec_rows()
    for column in ("filed", "start", "end"):
        df[column] = pd.to_datetime(df[column], errors="coerce")
    df = df.dropna(subset=SEC_DEDUPE_COLS).sort_values("filed", kind="mergesort")
    period_columns = ["start", "end"]
    amendment_mask = df["form"].str.endswith("/A", na=False)
    first_originals = df[~amendment_mask].drop_duplicates(period_columns, keep="first")
    amendments = df[amendment_mask]
    return (
        pd.concat([first_originals, amendments])
        .drop_duplicates(period_columns, keep="last")
        .loc[:, SEC_DEDUPE_COLS]
    )


def format_sec_candidate_block(matches: pd.DataFrame) -> str:
    lines = ["  SEC candidates:"]
    for _, row in matches.sort_values(["end", "start", "filed"]).iterrows():
        lines.append(
            "    "
            f"filed={date_str(row['filed'])} "
            f"period={date_str(row['start'])}..{date_str(row['end'])} "
            f"value={format_source_log_value(row['val'])}"
        )
    return "\n".join(lines)


def select_sec_fact(
    df: pd.DataFrame,
    description: str,
    expected_start: pd.Timestamp,
    expected_end: pd.Timestamp,
    *,
    log_errors: bool = True,
) -> pd.Series | None:
    if df.empty:
        return None
    tolerance = pd.DateOffset(months=1)
    min_start = expected_start - tolerance
    max_start = expected_start + tolerance
    min_end = expected_end - tolerance
    max_end = expected_end + tolerance
    matches = df[
        df["start"].between(min_start, max_start, inclusive="neither")
        & df["end"].between(min_end, max_end, inclusive="neither")
    ]
    match_count = len(matches)
    if match_count == 1:
        return matches.iloc[0]
    if log_errors:
        warning_args = (
            description,
            date_str(min_start),
            date_str(max_start),
            date_str(min_end),
            date_str(max_end),
        )
        if match_count == 0:
            logger.warning(
                "SEC fact lookup returned no matches: {} start=({}, {}) end=({}, {})",
                *warning_args,
            )
        else:
            logger.warning(
                "SEC fact lookup returned multiple matches: {} start=({}, {}) end=({}, {}) matches={}\n{}",
                *warning_args,
                match_count,
                format_sec_candidate_block(matches),
            )
    return None


def derive_sec_q4_value(
    value_kind: SecQ4ValueKind,
    df: pd.DataFrame,
    description_prefix: str,
    end: pd.Timestamp,
    *,
    log_errors: bool = True,
) -> int | float | None:
    annual = select_sec_fact(
        df,
        description=f"{description_prefix} annual {date_str(end)}",
        expected_start=end - pd.DateOffset(months=12),
        expected_end=end,
        log_errors=log_errors,
    )
    if annual is None:
        return None

    annual_start = annual["start"]
    q1_to_q3 = select_sec_fact(
        df,
        description=f"{description_prefix} Q1-Q3 from {date_str(annual_start)}",
        expected_start=annual_start,
        expected_end=annual_start + pd.DateOffset(months=9),
        log_errors=log_errors,
    )
    if q1_to_q3 is None:
        return None
    if value_kind == "average":
        return round(annual["val"] * 4 - q1_to_q3["val"] * 3)
    return annual["val"] - q1_to_q3["val"]


def lookup_sec_field_value(
    field: str,
    cik: str,
    metadata: SecQuarterMetadata,
    sec_rows: pd.DataFrame,
    *,
    q4_value_kind: SecQ4ValueKind,
    log_errors: bool = False,
) -> int | float | None:
    end = parse_timestamp(metadata.date)
    if end is None:
        return None
    period = metadata.period
    datum = select_sec_fact(
        sec_rows,
        description=f"CIK{cik} {field} {date_str(end)}",
        expected_start=end - pd.DateOffset(months=3),
        expected_end=end,
        log_errors=log_errors and period != "Q4",
    )
    if datum is not None:
        return datum["val"]
    if period != "Q4":
        return None

    return derive_sec_q4_value(
        q4_value_kind,
        sec_rows,
        f"CIK{cik} {field}",
        end,
        log_errors=log_errors,
    )


async def fetch_sec_concept_rows(cik: str, concept: str, unit: str) -> pd.DataFrame:
    text = await shared.cached_get(
        SEC_COMPANY_CONCEPT_URL.format(cik, concept),
        headers={"User-Agent": SEC_USER_AGENT},
    )
    data = json.loads(text)
    unit_rows = data.get("units", {}).get(unit, [])
    if len(unit_rows) == 0:
        logger.warning(
            'SEC concept {} response had empty units["{}"] data for CIK {}; skipping',
            concept,
            unit,
            cik,
        )
        return empty_sec_rows()
    return dedupe_sec_rows(unit_rows)


async def fetch_first_available_sec_field(
    cik: str,
    field: str,
) -> tuple[SecFieldSpec, pd.DataFrame] | None:
    for spec in SEC_FIELD_SPECS.get(field, ()):
        try:
            sec_rows = await fetch_sec_concept_rows(cik, spec.concept, spec.unit)
        except Exception as exc:
            logger.warning(
                "SEC concept {} fetch/processing failed for CIK {}; skipping: {}",
                spec.concept,
                cik,
                exc,
            )
            continue
        if not sec_rows.empty:
            return spec, sec_rows
    return None


async def fetch_fmp_income_statements(
    market: Literal["j", "t", "u"],
    symbol: str,
    periods: int,
) -> dict[str, dict]:
    params = {
        "apikey": FMP_API_KEY,
        "limit": periods,
        "period": "quarter",
    }
    if market == "u":
        url = "https://financialmodelingprep.com/stable/income-statement"
        params["symbol"] = symbol
        eps_field = "epsDiluted"
    else:
        url = (
            f"https://financialmodelingprep.com/api/v3/income-statement/"
            f"{add_suffix(market, symbol)}"
        )
        eps_field = "epsdiluted"
    text = await shared.cached_get(url, params)
    return normalize_income_statement_rows(
        json.loads(text),
        field_map=xps_field_map("weightedAverageShsOutDil", eps_field),
        date_field="date",
        metadata_fields={
            "cik": "cik",
            "quarter": "period",
        },
    )


async def fetch_massive_income_statements(symbol: str, periods: int) -> dict[str, dict]:
    params = {
        "tickers": symbol,
        "timeframe": "quarterly",
        "limit": periods,
        "sort": "period_end.desc",
        "apiKey": MASSIVE_API_KEY,
    }
    text = await shared.cached_get(
        "https://api.massive.com/stocks/financials/v1/income-statements", params
    )
    return normalize_income_statement_rows(
        json.loads(text)["results"] or [],
        field_map=xps_field_map(
            "diluted_shares_outstanding", "diluted_earnings_per_share"
        ),
        date_field="period_end",
        metadata_fields={
            "cik": "cik",
            "quarter": "fiscal_quarter",
        },
    )


async def fetch_finnhub_income_statements(symbol: str, periods: int) -> dict[str, dict]:
    params = {
        "symbol": symbol,
        "statement": "ic",
        "freq": "quarterly",
        "preliminary": "false",
        "token": FINNHUB_API_KEY,
    }
    text = await shared.cached_get("https://finnhub.io/api/v1/stock/financials", params)

    rows = sorted(
        json.loads(text)["financials"] or [],
        key=lambda row: row["period"],
        reverse=True,
    )[:periods]
    for row in rows:
        if any(
            has_source_field_value(value := to_source_number(row.get(field)))
            and value != 0
            for field in ("bankInterestIncome", "bankNonInterestIncome")
        ):
            row["is_bank"] = True
            row["revenue"] = bank_gross_revenue(
                row.get("bankInterestIncome"), row.get("bankNonInterestIncome")
            )
    normalized_rows = normalize_income_statement_rows(
        rows,
        field_map=xps_field_map("dilutedAverageSharesOutstanding", "dilutedEPS"),
        date_field="period",
        metadata_fields={"is_bank": "is_bank"},
        base_field_scale=FINNHUB_MILLION_SCALE,
    )
    for row in normalized_rows.values():
        if row["is_bank"] is None:
            del row["is_bank"]
    return normalized_rows


def normalize_tiingo_income_statement_rows(statements: list[dict]) -> dict[str, dict]:
    """Normalize Tiingo's nested quarterly income-statement response."""
    rows = []
    field_map = xps_field_map("shareswaDil", "epsDil")
    for statement in statements:
        if normalize_fiscal_quarter(statement.get("quarter")) is None:
            continue
        statement_data = statement.get("statementData", {})
        if not isinstance(statement_data, dict):
            continue
        income_statement = statement_data.get("incomeStatement", [])
        if not isinstance(income_statement, list) or "date" not in statement:
            continue
        values = {
            entry.get("dataCode"): entry.get("value")
            for entry in income_statement
            if isinstance(entry, dict) and entry.get("dataCode") is not None
        }
        rows.append({"date": statement["date"], **values})
    normalized_rows = normalize_income_statement_rows(
        rows,
        field_map=field_map,
        date_field="date",
        metadata_fields={"interestExpense": "intexp"},
    )
    for row in normalized_rows.values():
        expense = to_source_number(row.pop("interestExpense"))
        if has_source_field_value(expense):
            row["interestExpense"] = expense
    return normalized_rows


async def fetch_tiingo_income_statements(symbol: str, periods: int) -> dict[str, dict]:
    params = {
        # Use Tiingo's latest restated values, whose dates are fiscal period ends.
        "asReported": "false",
        "startDate": quarterly_start_date("u", periods, START_DATE_PADDING),
    }
    text = await shared.cached_get(
        TIINGO_FUNDAMENTALS_STATEMENTS_URL.format(symbol),
        params,
        headers={"Authorization": f"Token {TIINGO_API_KEY}"},
    )
    rows = normalize_tiingo_income_statement_rows(json.loads(text))
    return dict(sorted(rows.items())[-periods:])


def normalize_simfin_income_statement_rows(
    companies: list[dict], weighted_shares: list[dict]
) -> dict[str, dict]:
    # SimFin can return cumulative share periods even with a quarterly filter.
    shares_by_period = {
        (str(row.get("pid")), str(row.get("fyear")), quarter): row
        for row in weighted_shares
        if (quarter := normalize_fiscal_quarter(row.get("period"))) is not None
    }
    rows = []
    for company in companies:
        # Insurance revenue is passed through without a bank-like correction.
        # PGR matched reported revenue, but Allstate checks found A&H premiums
        # missing from revenue and investment-gains values matching pension
        # expense. Other providers also differ in investment income treatment.
        # Responses lack enough reliable components for a general repair, so
        # preserve provider values and leave discrepancies to normal consensus.
        revenue_field = (
            "Net Revenue" if company.get("template") == "INSURANCES" else "Revenue"
        )
        derived_by_period = {
            (str(row.get("Fiscal Year")), quarter): row
            for statement in company.get("statements", [])
            if statement.get("statement") == "DERIVED"
            for row in statement.get("data", [])
            if (quarter := normalize_fiscal_quarter(row.get("Fiscal Period")))
            is not None
            and not row.get("TTM")
        }
        for statement in company.get("statements", []):
            if statement.get("statement") != "PL":
                continue
            for row in statement.get("data", []):
                quarter = normalize_fiscal_quarter(row.get("Fiscal Period"))
                if quarter is None or row.get("TTM"):
                    continue
                # Statement report dates may be rounded to calendar month ends;
                # weighted shares use actual fiscal dates. Join by fiscal period.
                shares_row = shares_by_period.get(
                    (str(company.get("id")), str(row.get("Fiscal Year")), quarter),
                    {},
                )
                shares = sanitize_source_field_value(
                    "weightedAverageShsOutDil",
                    to_source_number(shares_row.get("diluted")),
                )
                earnings = to_source_number(
                    row.get("Net Income Available to Common Shareholders")
                )
                derived_row = derived_by_period.get(
                    (str(row.get("Fiscal Year")), quarter), {}
                )
                eps = to_source_number(derived_row.get("Earnings Per Share, Diluted"))
                if (
                    not has_source_field_value(eps)
                    and has_source_field_value(earnings)
                    and has_source_field_value(shares)
                ):
                    eps = round(earnings / shares, 6)
                is_bank = company.get("template") == "BANKS"
                revenue = (
                    bank_gross_revenue(
                        row.get("Total Interest Income"),
                        row.get("Total Non-Interest Income"),
                        net_revenue=row.get("Net Revenue"),
                        interest_expense=row.get("Total Interest Expense"),
                    )
                    if is_bank
                    else to_source_number(row.get(revenue_field))
                )
                rows.append(
                    {
                        "date": row.get("Report Date"),
                        "quarter": quarter,
                        "revenue": revenue,
                        "weightedAverageShsOutDil": shares,
                        EPS_XPS_FIELD: eps,
                        "is_bank": True if is_bank else None,
                    }
                )
    normalized_rows = normalize_income_statement_rows(
        rows,
        field_map=xps_field_map("weightedAverageShsOutDil", EPS_XPS_FIELD),
        date_field="date",
        metadata_fields={"quarter": "quarter", "is_bank": "is_bank"},
    )
    for row in normalized_rows.values():
        if row.get("is_bank") is None:
            row.pop("is_bank")
    return normalized_rows


async def fetch_simfin_income_statements(symbol: str, periods: int) -> dict[str, dict]:
    params = {
        "ticker": symbol,
        "period": "Q1,Q2,Q3,Q4",
        "start": quarterly_start_date("u", periods, START_DATE_PADDING),
        "ttm": "false",
    }
    headers = {"Authorization": f"api-key {SIMFIN_API_KEY}"}
    statements_text, shares_text = await asyncio.gather(
        shared.cached_get(
            SIMFIN_STATEMENTS_URL,
            {**params, "statements": "PL,DERIVED", "asreported": "false"},
            headers=headers,
        ),
        shared.cached_get(SIMFIN_WEIGHTED_SHARES_URL, params, headers=headers),
    )
    rows = normalize_simfin_income_statement_rows(
        json.loads(statements_text), json.loads(shares_text)
    )
    return dict(sorted(rows.items())[-periods:])


def diluted_eps_from_reported_income(
    income_statement_row: dict, diluted_shares: int | float | None
) -> float | None:
    if not diluted_shares:
        return None
    net_income_applicable = to_source_number(
        income_statement_row.get("netIncomeApplicableToCommonShares")
    )
    if net_income_applicable is not None:
        earnings = net_income_applicable
    else:
        net_income = to_source_number(income_statement_row.get("netIncome"))
        preferred_adjustments = to_source_number(
            income_statement_row.get("preferredStockAndOtherAdjustments")
        )
        if preferred_adjustments is not None and net_income is not None:
            earnings = net_income - preferred_adjustments
        else:
            earnings = net_income
    if earnings is None:
        return None
    return round(earnings / diluted_shares, 6)


async def fetch_eodhd_fundamentals(symbol: str) -> dict:
    params = {
        "api_token": EODHD_API_KEY,
        "fmt": "json",
        "filter": (
            "Financials::Income_Statement::quarterly,"
            "Financials::Balance_Sheet::quarterly"
        ),
    }
    text = await shared.cached_get(
        EODHD_FUNDAMENTALS_URL.format(f"{symbol}.US"), params
    )
    return json.loads(text)


async def fetch_eodhd_income_statements(symbol: str, periods: int) -> dict[str, dict]:
    data = await fetch_eodhd_fundamentals(symbol)
    income_statement = data.get("Financials::Income_Statement::quarterly", {})
    balance_sheet = data.get("Financials::Balance_Sheet::quarterly", {})

    rows = {}
    for income_date, income_row in sorted(income_statement.items(), reverse=True):
        if not isinstance(income_row, dict):
            continue

        balance_sheet_row = (
            select_eodhd_balance_sheet_row(income_date, balance_sheet) or {}
        )
        diluted_shares = to_source_number(
            balance_sheet_row.get("commonStockSharesOutstanding")
        )
        normalized_row = {
            "revenue": sanitize_source_field_value(
                "revenue", to_source_number(income_row.get("totalRevenue"))
            ),
            "weightedAverageShsOutDil": sanitize_source_field_value(
                "weightedAverageShsOutDil", diluted_shares
            ),
        }
        normalized_row[EPS_XPS_FIELD] = sanitize_source_field_value(
            EPS_XPS_FIELD,
            diluted_eps_from_reported_income(income_row, diluted_shares),
        )
        rows[income_date] = normalized_row
        if len(rows) >= periods:
            break
    return rows


def field_has_consensus(field: str, lhs: int | float, rhs: int | float) -> bool:
    if field == EPS_XPS_FIELD and abs(float(lhs) - float(rhs)) < EPS_ABS_TOLERANCE:
        return True
    return source_log_diff(lhs, rhs) < SOURCE_DIFF_THRESHOLD


def usable_source_values(
    source_values: dict[str, int | float | None],
    *,
    include_sec: bool = True,
) -> list[tuple[str, int | float]]:
    source_names = us_income_statement_source_order(include_sec=include_sec)
    values: list[tuple[str, int | float]] = []
    for source_name in source_names:
        value = source_values.get(source_name)
        if not has_source_field_value(value):
            continue
        values.append((source_name, value))
    return values


def build_connected_consensus_groups(
    field: str,
    values: list[tuple[str, int | float]],
) -> list[tuple[tuple[str, int | float], ...]]:
    adjacent_sources = {source_name: set() for source_name, _ in values}
    for (lhs_name, lhs_value), (rhs_name, rhs_value) in combinations(values, 2):
        if not field_has_consensus(field, lhs_value, rhs_value):
            continue
        adjacent_sources[lhs_name].add(rhs_name)
        adjacent_sources[rhs_name].add(lhs_name)

    consensus_groups = []
    visited_sources = set()
    for source_name, _ in values:
        if source_name in visited_sources or not adjacent_sources[source_name]:
            continue

        group_names = set()
        pending_sources = [source_name]
        visited_sources.add(source_name)
        while pending_sources:
            current_source = pending_sources.pop()
            group_names.add(current_source)
            for adjacent_source in adjacent_sources[current_source]:
                if adjacent_source in visited_sources:
                    continue
                visited_sources.add(adjacent_source)
                pending_sources.append(adjacent_source)

        consensus_groups.append(
            tuple(item for item in values if item[0] in group_names)
        )
    return consensus_groups


def choose_consensus_group(
    groups: list[tuple[tuple[str, int | float], ...]],
) -> tuple[tuple[str, int | float], ...] | None:
    if not groups:
        return None

    largest_group_size = max(len(group) for group in groups)
    largest_groups = [group for group in groups if len(group) == largest_group_size]
    if len(largest_groups) == 1:
        return largest_groups[0]
    return None


def resolve_source_consensus(
    field: str,
    source_values: dict[str, int | float | None],
) -> Consensus | None:
    values = usable_source_values(source_values)
    consensus_group = choose_consensus_group(
        build_connected_consensus_groups(field, values)
    )
    if consensus_group is None:
        return None

    return Consensus(
        value=sum(value for _, value in consensus_group) / len(consensus_group),
        sources=tuple(name for name, _ in consensus_group),
    )


def format_source_log_value(value: int | float | None) -> str:
    if not has_source_field_value(value):
        return "missing"
    value = float(value)
    if value.is_integer():
        return f"{int(value):,}"
    return f"{value:,.6f}".rstrip("0").rstrip(".")


def format_source_field_block(
    field: str,
    source_values: dict[str, int | float | None],
    quarter_key: str,
) -> str:
    lines = [f"  {field}:"]
    for source_name in us_income_statement_source_order(include_sec=True):
        lines.append(
            "    "
            f"{SOURCE_LABELS[source_name]:<8} "
            f"date={quarter_key:<10} "
            f"value={format_source_log_value(source_values.get(source_name))}"
        )
    return "\n".join(lines)


def format_source_fetch_error(error: Exception) -> str:
    """Summarize provider failures without logging request URLs or API keys."""
    if isinstance(error, HTTPStatusError):
        return f"HTTP {error.response.status_code}"
    return type(error).__name__


async def fetch_us_income_statement_source(
    source: USIncomeStatementSource,
    symbol: str,
    periods: int,
) -> tuple[str, SourceIncomeStatementRows | None]:
    try:
        return source.name, await source.fetcher(symbol, periods)
    except (HTTPError, json.JSONDecodeError) as error:
        logger.warning(
            "{} income statements unavailable for {}: {}; skipping source",
            source.label,
            symbol,
            format_source_fetch_error(error),
        )
        return source.name, None
    except Exception:
        logger.exception(
            "{} income statement fetch failed unexpectedly for {}; skipping source",
            source.label,
            symbol,
        )
        return source.name, None


async def fetch_us_income_statement_sources(
    symbol: str, periods: int
) -> IncomeStatementSources:
    results = await asyncio.gather(
        *(
            fetch_us_income_statement_source(source, symbol, periods)
            for source in ENABLED_US_INCOME_STATEMENT_SOURCES
        )
    )
    return {name: rows if rows is not None else {} for name, rows in results}


def iter_sec_metadata_periods(
    aligned_quarters: AlignedQuarters,
) -> Iterator[tuple[str, list[SourcePeriod]]]:
    for source_name in SEC_METADATA_SOURCES:
        for quarter_key, quarter in aligned_quarters.items():
            source_periods = quarter.source_periods.get(source_name, [])
            if source_periods:
                yield quarter_key, source_periods


def select_sec_cik(aligned_quarters: AlignedQuarters) -> str | None:
    # TODO: Revisit CIK source/date ordering. This currently prefers any FMP CIK
    # over Massive, independently of the source row chosen for quarter metadata.
    for _, source_periods in iter_sec_metadata_periods(aligned_quarters):
        for source_period in source_periods:
            cik = format_sec_cik(source_period.row.get("cik"))
            if cik is not None:
                return cik
    return None


def build_sec_quarter_metadata(
    aligned_quarters: AlignedQuarters,
) -> dict[str, SecQuarterMetadata]:
    metadata = {}
    for quarter_key, source_periods in iter_sec_metadata_periods(aligned_quarters):
        if quarter_key in metadata:
            continue
        source_period = source_periods[0]
        period = normalize_fiscal_quarter(source_period.row.get("quarter"))
        if period is not None:
            metadata[quarter_key] = SecQuarterMetadata(
                date=source_period.date,
                period=period,
            )
    return metadata


async def fetch_sec_values_for_quarters(
    cik: str,
    metadata_by_quarter: dict[str, SecQuarterMetadata],
    fields: list[str],
) -> dict[str, dict[str, int | float]]:
    """Fetch usable SEC field values keyed by aligned quarter."""

    async def fetch_field_values(field_name: str) -> dict[str, int | float]:
        available = await fetch_first_available_sec_field(cik, field_name)
        if available is None:
            return {}
        spec, sec_rows = available

        values = {}
        for quarter_key, metadata in metadata_by_quarter.items():
            value = lookup_sec_field_value(
                field_name,
                cik,
                metadata,
                sec_rows,
                q4_value_kind=spec.q4_value_kind,
            )
            value = sanitize_source_field_value(field_name, value)
            if value is not None:
                values[quarter_key] = value
        return values

    values_by_quarter = {}
    field_names = dict.fromkeys(fields)
    field_values = await asyncio.gather(
        *(fetch_field_values(field_name) for field_name in field_names)
    )
    for field_name, values in zip(field_names, field_values, strict=True):
        for quarter_key, value in values.items():
            values_by_quarter.setdefault(quarter_key, {})[field_name] = value
    return values_by_quarter


async def add_sec_reference_values(
    symbol: str,
    aligned_quarters: AlignedQuarters,
    fields: list[str],
) -> None:
    """Add usable SEC facts to aligned US quarters as reference-source values."""
    cik = select_sec_cik(aligned_quarters)
    if cik is None:
        logger.warning("SEC reference unavailable for {}: no FMP/Massive CIK", symbol)
        return

    metadata_by_quarter = build_sec_quarter_metadata(aligned_quarters)
    if not metadata_by_quarter:
        logger.warning(
            "SEC reference unavailable for {}: no FMP/Massive quarter metadata",
            symbol,
        )
        return

    values_by_quarter = await fetch_sec_values_for_quarters(
        cik,
        metadata_by_quarter,
        fields,
    )
    for quarter_key, field_values in values_by_quarter.items():
        quarter = aligned_quarters[quarter_key]
        for field_name, value in field_values.items():
            quarter.fields.setdefault(field_name, {})["sec"] = value


def drop_incomplete_latest_us_quarter(
    symbol: str,
    quarters: ResolvedQuarters,
    required_fields: list[str],
) -> ResolvedQuarters:
    """Ignore only the newest quarter when any required field lacks consensus."""
    if not quarters:
        return quarters

    latest_date = max(quarters)
    latest_quarter = quarters[latest_date]
    unresolved_fields = [
        field_name
        for field_name in required_fields
        if latest_quarter.get(field_name) is None
    ]
    if not unresolved_fields:
        return quarters

    logger.warning(
        "Dropping latest {} quarter {}: required fields lack consensus: {}",
        symbol,
        latest_date,
        ", ".join(unresolved_fields),
    )
    return {
        quarter_date: quarter
        for quarter_date, quarter in quarters.items()
        if quarter_date != latest_date
    }


def resolve_us_quarter_consensus(
    quarter: AlignedQuarter,
    required_fields: list[str],
) -> ResolvedQuarter:
    """Resolve fields silently; warnings depend on the selected metric window."""
    resolved_quarter = {}
    for field_name in required_fields:
        source_values = quarter.fields.get(field_name, {})
        consensus = resolve_source_consensus(field_name, source_values)
        resolved_quarter[field_name] = (
            consensus.value if consensus is not None else None
        )
    return resolved_quarter


def select_us_metric_quarters(
    symbol: str,
    quarters: ResolvedQuarters,
    required_fields: list[str],
    periods: int,
    *,
    aligned_quarters: AlignedQuarters,
) -> ResolvedQuarters:
    """Select one metric's history and warn only about its selected window."""
    eligible_quarters = drop_incomplete_latest_us_quarter(
        symbol, quarters, required_fields
    )
    selected = select_latest_required_quarters(
        eligible_quarters,
        periods,
        symbol=symbol,
        quarter_label="aligned quarters",
    )
    for anchor_date, quarter in selected.items():
        for field_name, value in quarter.items():
            if value is not None:
                continue
            source_values = aligned_quarters[anchor_date].fields.get(field_name, {})
            logger.warning(
                "No consensus for {} quarter {} field={}\n{}",
                symbol,
                anchor_date,
                field_name,
                format_source_field_block(field_name, source_values, anchor_date),
            )
    return selected


async def resolve_us_income_statement_quarters(
    symbol: str,
    source_rows: IncomeStatementSources,
    periods: int,
    *,
    field_groups: dict[str, tuple[str, ...]] | None = None,
) -> ResolvedXpsQuarters:
    """Align provider data and resolve each metric's quarterly history."""
    groups = XPS_FIELD_GROUPS if field_groups is None else field_groups
    required_fields = list(
        dict.fromkeys(field for fields in groups.values() for field in fields)
    )

    aligned_quarters = build_aligned_source_quarters(source_rows)

    if shared.ENABLE_SEC_REFERENCE:
        await add_sec_reference_values(
            symbol,
            aligned_quarters,
            required_fields,
        )

    # Resolve shared fields once, then select each metric's window independently.
    metric_histories = split_xps_quarters(
        {
            anchor_date: resolve_us_quarter_consensus(quarter, required_fields)
            for anchor_date, quarter in aligned_quarters.items()
        },
        field_groups=groups,
    )
    resolved_quarters: ResolvedXpsQuarters = {}
    selection_error = None
    for column, metric_quarters in metric_histories.items():
        try:
            selected = select_us_metric_quarters(
                symbol,
                metric_quarters,
                list(groups[column]),
                periods,
                aligned_quarters=aligned_quarters,
            )
        except ValueError as exc:
            selection_error = exc
            logger.warning("Skipping {} for {}: {}", column, symbol, exc)
            continue
        resolved_quarters[column] = selected
    if not resolved_quarters:
        assert selection_error is not None
        raise selection_error

    if shared.ENABLE_XPS_DIAGNOSTICS:
        selected_quarters = {
            anchor_date: aligned_quarters[anchor_date]
            for quarters in resolved_quarters.values()
            for anchor_date in quarters
        }
        record_xps_diagnostics(symbol, selected_quarters)

    return resolved_quarters


async def fetch_resolved_income_statement_quarters(
    market: Literal["j", "t", "u"],
    symbol: str,
    periods: int,
    *,
    field_groups: dict[str, tuple[str, ...]] | None = None,
) -> ResolvedXpsQuarters:
    if market == "t":
        quarters = await fetch_finmind_taiwan_income_statements(symbol, periods)
    elif market == "j":
        fmp_rows = await fetch_fmp_income_statements(market, symbol, periods)
        quarters = select_latest_required_quarters(fmp_rows, periods, symbol=symbol)
    else:
        source_rows = await fetch_us_income_statement_sources(
            symbol, periods + US_LATEST_PADDING
        )
        return await resolve_us_income_statement_quarters(
            symbol, source_rows, periods, field_groups=field_groups
        )
    return split_xps_quarters(quarters, field_groups=field_groups)


def build_quarterly_xps_inputs(
    resolved_quarters: ResolvedXpsQuarters,
) -> XpsSeries:
    """Derive dated quarterly metric inputs without validating completeness."""
    fields_by_metric = GROWTH_FIELD_GROUPS | XPS_FIELD_GROUPS
    inputs = {}
    for column, quarters in resolved_quarters.items():
        df = pd.DataFrame.from_dict(quarters, orient="index")
        df.index = pd.to_datetime(df.index) + pd.Timedelta(days=1)
        fields = fields_by_metric[column]
        df = df.reindex(columns=list(fields))
        inputs[column] = (
            df["revenue"] / df["weightedAverageShsOutDil"]
            if column == "rps"
            else df[fields[0]]
        ).rename(column)
    return inputs


def complete_and_roll_xps(xps: XpsSeries, window: int) -> XpsSeries:
    """Validate and roll each series on its own dates."""
    complete = {
        column: values.sort_index().rolling(window).sum().iloc[window - 1 :]
        for column, values in xps.items()
        if not values.empty and values.notna().all()
    }
    if not complete:
        raise shared.UnavailableHistoryError(
            "neither a complete RPS nor EPS series is available"
        )
    return complete


def build_xps_series(resolved_quarters: ResolvedXpsQuarters) -> XpsSeries:
    """Roll each metric over its selected quarterly window, preserving failures."""
    return complete_and_roll_xps(
        build_quarterly_xps_inputs(resolved_quarters), QUARTERS_PER_YEAR
    )


async def fetch_xps(
    market: Literal["c", "j", "t", "u"],
    symbol: str,
    q: int,
) -> XpsSeries:
    """Fetch trailing annual metrics for q quarters, including a starting value.

    Preserve monthly updates for crypto and quarterly updates for stocks.
    """
    if market == "c":
        periods = q * 3 + PRICE_COVERAGE_PADDING
        return await fetch_token_terminal_monthly_xps(symbol, periods)

    periods = q + PRICE_COVERAGE_PADDING
    input_periods = periods + (QUARTERS_PER_YEAR - 1)
    resolved_quarters = await fetch_resolved_income_statement_quarters(
        market, symbol, input_periods
    )
    return build_xps_series(resolved_quarters)


def growth_observation_count(market: Literal["c", "j", "t", "u"]) -> int:
    """Count trailing annual observations across one year, including both endpoints."""
    return (MONTHS_PER_YEAR if market == "c" else QUARTERS_PER_YEAR) + 1


async def fetch_growth_series(
    market: Literal["c", "j", "t", "u"], symbol: str
) -> XpsSeries:
    """Fetch one year of trailing annual metrics, including the starting value."""
    observations = growth_observation_count(market)
    if market == "c":
        return await fetch_token_terminal_monthly_xps(
            symbol, observations, total_revenue=True
        )

    input_quarters = observations + (QUARTERS_PER_YEAR - 1)
    quarters = await fetch_resolved_income_statement_quarters(
        market, symbol, input_quarters, field_groups=GROWTH_FIELD_GROUPS
    )
    return build_xps_series(quarters)


async def calc_px(
    market: Literal["c", "j", "t", "u"], symbol: str, q: int
) -> pd.DataFrame:
    price, xps = await asyncio.gather(
        shared.get_price_series(market, symbol, 91 * q, False, adjust_dividends=False),
        fetch_xps(market, symbol, q),
    )
    price = price.ffill()
    index = price.index
    if price.empty or pd.isna(price.iloc[0]):
        raise shared.UnavailableHistoryError("initial price is missing")
    result = pd.DataFrame(index=index)
    initial_values = []
    for column, ratio in (("rps", "ps"), ("eps", "pe")):
        values = xps.get(column, pd.Series(dtype=float, index=pd.DatetimeIndex([])))
        denominator = (
            values.reindex(values.index.union(index, sort=True))
            .ffill()
            .reindex(index)
        )
        initial_values.append(denominator.iloc[0])
        if column == "eps":
            denominator = denominator.where(denominator > 0)
        result[ratio] = price / denominator
        result.attrs[f"{ratio}_dates"] = pd.DatetimeIndex(values.index)
    if all(pd.isna(value) for value in initial_values):
        raise shared.UnavailableHistoryError("initial RPS and EPS values are missing")
    return result
