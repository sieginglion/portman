import json
from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest

from backend import valuation


@pytest.mark.parametrize("market", ["j", "t", "u"])
@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize(("price_padding", "start_padding"), [(1, 1), (1, 2), (2, 1)])
async def test_stock_valuation_keeps_exact_history_padding_through_the_pipeline(
    market, q, price_padding, start_padding
):
    quarter_dates = pd.date_range("2024-03-31", periods=8, freq="QE")
    dates = quarter_dates.strftime("%Y-%m-%d").tolist()
    prices = pd.Series(
        100.0,
        index=pd.date_range(end="2026-01-01", periods=91 * q),
    )

    async def provider_response(url, params, **kwargs):
        if url == valuation.FINMIND_API_URL:
            fields = (
                (("Revenue", 100_000_000), ("EPS", 1))
                if params["dataset"] == "TaiwanStockFinancialStatements"
                else (("OrdinaryShare", 0),)
            )
            return json.dumps(
                {
                    "data": [
                        {
                            "date": date,
                            "type": field,
                            "value": 100_000_000
                            if field == "OrdinaryShare"
                            else i * scale,
                        }
                        for i, date in enumerate(dates, start=1)
                        for field, scale in fields
                    ]
                }
            )
        if url == "https://finnhub.io/api/v1/stock/financials":
            return json.dumps(
                {
                    "financials": [
                        {
                            "period": date,
                            "revenue": 100 * i,
                            "dilutedAverageSharesOutstanding": 10,
                            "dilutedEPS": i,
                        }
                        for i, date in enumerate(dates, start=1)
                    ]
                }
            )
        assert url.startswith("https://financialmodelingprep.com/")
        assert params["limit"] == q + price_padding + 3 + (market == "u")
        eps_field = "epsDiluted" if market == "u" else "epsdiluted"
        return json.dumps(
            [
                {
                    "date": date,
                    "revenue": 100_000_000 * i,
                    "weightedAverageShsOutDil": 10_000_000,
                    eps_field: i,
                }
                for i, date in reversed(list(enumerate(dates, start=1)))
            ][: params["limit"]]
        )

    sources = tuple(
        source
        for source in valuation.US_INCOME_STATEMENT_SOURCES
        if source.name in ("fmp", "finnhub")
    )
    with (
        patch.object(valuation, "PRICE_COVERAGE_PADDING", price_padding),
        patch.object(valuation, "START_DATE_PADDING", start_padding),
        patch.object(valuation, "ENABLED_US_INCOME_STATEMENT_SOURCES", sources),
        patch.object(valuation.shared, "ENABLE_SEC_REFERENCE", False),
        patch.object(valuation.shared, "ENABLE_XPS_DIAGNOSTICS", False),
        patch.object(
            valuation.shared, "cached_get", new=AsyncMock(side_effect=provider_response)
        ),
        patch.object(
            valuation.shared, "get_price_series", new=AsyncMock(return_value=prices)
        ) as get_prices,
    ):
        result = await valuation.calc_px(market, "TEST", q)

    get_prices.assert_awaited_once_with(
        market, "TEST", 91 * q, False, adjust_dividends=False
    )
    # Coverage padding supplies the denominator at the first price date,
    # independently of the provider request start-date padding.
    periods = q + price_padding
    metric_dates = quarter_dates[-periods:] + pd.Timedelta(days=1)
    expected_eps = pd.Series(
        [sum(range(end - 3, end + 1)) for end in range(9 - periods, 9)],
        index=metric_dates,
        dtype=float,
    ).reindex(prices.index, method="ffill")

    assert result.iloc[0].notna().all()
    pd.testing.assert_series_equal(result["pe"], (prices / expected_eps).rename("pe"))
    pd.testing.assert_series_equal(
        result["ps"], (prices / (expected_eps * 10)).rename("ps")
    )
    for ratio in ("ps", "pe"):
        pd.testing.assert_index_equal(result.attrs[f"{ratio}_dates"], metric_dates)
