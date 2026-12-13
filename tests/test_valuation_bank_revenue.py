import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest

from backend import valuation

GROSS_REVENUE = 82_460_000_000
NET_REVENUE = 57_347_000_000
INTEREST_EXPENSE = 25_113_000_000
DILUTED_SHARES = 2_694_200_000
QUARTER_END = "2026-06-30"


def bank_sources():
    return tuple(
        source
        for source in valuation.US_INCOME_STATEMENT_SOURCES
        if source.name in {"fmp", "massive", "finnhub", "tiingo", "simfin"}
    )


@pytest.fixture
def jpm_responses():
    """Relevant fields from JPM Q2 2026 responses captured on 2026-10-27."""
    return {
        "fmp": [
            {
                "date": QUARTER_END,
                "period": "Q2",
                "cik": "0000019617",
                "revenue": GROSS_REVENUE,
                "interestExpense": INTEREST_EXPENSE,
                "weightedAverageShsOutDil": DILUTED_SHARES,
                "epsDiluted": 7.7,
            }
        ],
        "massive": {
            "results": [
                {
                    "period_end": QUARTER_END,
                    "fiscal_quarter": 2,
                    "cik": "0000019617",
                    "revenue": GROSS_REVENUE,
                    "cost_of_revenue": INTEREST_EXPENSE,
                    "gross_profit": NET_REVENUE,
                    "diluted_shares_outstanding": DILUTED_SHARES,
                    "diluted_earnings_per_share": 7.7,
                }
            ]
        },
        "finnhub": {
            "symbol": "JPM",
            "financials": [
                {
                    "period": QUARTER_END,
                    "bankInterestIncome": 50624,
                    "bankNonInterestIncome": 31836,
                    "netInterestIncome": 25511,
                    "interestExpense": 25113,
                    "dilutedAverageSharesOutstanding": 2694.2,
                    "dilutedEPS": 7.7,
                }
            ],
        },
        "tiingo": [
            {
                "date": QUARTER_END,
                "quarter": 2,
                "year": 2026,
                "statementData": {
                    "incomeStatement": [
                        {"dataCode": "revenue", "value": NET_REVENUE},
                        {"dataCode": "intexp", "value": 0},
                        {"dataCode": "shareswaDil", "value": DILUTED_SHARES},
                        {"dataCode": "epsDil", "value": 7.7},
                    ]
                },
            }
        ],
        "simfin": [
            {
                "id": 123,
                "template": "BANKS",
                "statements": [
                    {
                        "statement": "PL",
                        "data": [
                            {
                                "Fiscal Year": 2026,
                                "Fiscal Period": "Q2",
                                "Report Date": QUARTER_END,
                                "TTM": 0,
                                "Net Revenue": NET_REVENUE,
                                "Total Interest Income": 50_624_000_000,
                                "Total Non-Interest Income": 31_836_000_000,
                                "Total Interest Expense": -INTEREST_EXPENSE,
                            }
                        ],
                    },
                    {
                        "statement": "DERIVED",
                        "data": [
                            {
                                "Fiscal Year": 2026,
                                "Fiscal Period": "Q2",
                                "TTM": 0,
                                "Earnings Per Share, Diluted": 7.85205,
                            }
                        ],
                    },
                ],
            }
        ],
        "simfin_shares": [
            {"pid": 123, "fyear": 2026, "period": "Q2", "diluted": DILUTED_SHARES}
        ],
    }


@pytest.mark.parametrize("expense", [0, INTEREST_EXPENSE, -INTEREST_EXPENSE])
def test_jpm_pipeline_uses_reported_revenues_for_consensus(jpm_responses, expense):
    entries = jpm_responses["tiingo"][0]["statementData"]["incomeStatement"]
    interest = next(entry for entry in entries if entry["dataCode"] == "intexp")
    interest["value"] = expense

    async def cached_response(url, params, *, headers=None):
        if "weighted-shares-outstanding" in url:
            key = "simfin_shares"
        else:
            key = next(
                name
                for name, domain in {
                    "fmp": "financialmodelingprep.com",
                    "massive": "api.massive.com",
                    "finnhub": "finnhub.io",
                    "tiingo": "api.tiingo.com",
                    "simfin": "prod.simfin.com",
                }.items()
                if domain in url
            )
        return json.dumps(jpm_responses[key])

    with (
        patch.object(valuation, "ENABLED_US_INCOME_STATEMENT_SOURCES", bank_sources()),
        patch.object(valuation.shared, "ENABLE_SEC_REFERENCE", False),
        patch.object(
            valuation.shared, "cached_get", new=AsyncMock(side_effect=cached_response)
        ),
    ):
        source_rows = asyncio.run(valuation.fetch_us_income_statement_sources("JPM", 1))
        resolved = asyncio.run(
            valuation.resolve_us_income_statement_quarters("JPM", source_rows, 1)
        )
        aligned = valuation.build_aligned_source_quarters(source_rows)[QUARTER_END]

    assert aligned.fields["revenue"] == {
        "fmp": GROSS_REVENUE,
        "massive": GROSS_REVENUE,
        "finnhub": None,
        "tiingo": NET_REVENUE,
        "simfin": None,
    }
    assert aligned.fields["epsDiluted"]["finnhub"] == 7.7
    assert aligned.fields["epsDiluted"]["simfin"] == 7.85205
    assert aligned.fields["weightedAverageShsOutDil"]["finnhub"] == DILUTED_SHARES
    assert aligned.fields["weightedAverageShsOutDil"]["simfin"] == DILUTED_SHARES
    assert resolved["rps"][QUARTER_END]["revenue"] == GROSS_REVENUE
    inputs = valuation.build_quarterly_xps_inputs(resolved)
    assert inputs["rps"].iloc[0] == pytest.approx(GROSS_REVENUE / DILUTED_SHARES)
    assert source_rows["tiingo"][QUARTER_END] == {
        "revenue": NET_REVENUE,
        "weightedAverageShsOutDil": DILUTED_SHARES,
        "epsDiluted": 7.7,
    }


def test_alignment_ignores_legacy_bank_metadata_across_quarters():
    source_rows: valuation.IncomeStatementSources = {
        "finnhub": {"2026-03-31": {"is_bank": True}},
        "tiingo": {
            "2026-03-31": {"revenue": 100, "interestExpense": 10},
            QUARTER_END: {"revenue": 120, "interestExpense": 0},
        },
    }
    with patch.object(valuation, "ENABLED_US_INCOME_STATEMENT_SOURCES", bank_sources()):
        aligned = valuation.build_aligned_source_quarters(source_rows)

    assert aligned["2026-03-31"].fields["revenue"]["tiingo"] == 100
    assert aligned[QUARTER_END].fields["revenue"]["tiingo"] == 120


@pytest.mark.parametrize(
    ("revenue", "expected"), [(100, 100_000_000), (0, None), (-1, None)]
)
def test_finnhub_uses_standard_revenue_for_banks(jpm_responses, revenue, expected):
    jpm_responses["finnhub"]["financials"][0]["revenue"] = revenue
    with patch.object(
        valuation.shared,
        "cached_get",
        new=AsyncMock(return_value=json.dumps(jpm_responses["finnhub"])),
    ):
        rows = asyncio.run(valuation.fetch_finnhub_income_statements("JPM", 1))

    assert rows[QUARTER_END] == {
        "revenue": expected,
        "weightedAverageShsOutDil": DILUTED_SHARES,
        "epsDiluted": 7.7,
    }


@pytest.mark.parametrize(("revenue", "expected"), [("100", 100), (0, None), (-1, None)])
def test_simfin_uses_standard_revenue_for_banks(jpm_responses, revenue, expected):
    row = jpm_responses["simfin"][0]["statements"][0]["data"][0]
    row["Revenue"] = revenue

    rows = valuation.normalize_simfin_income_statement_rows(
        jpm_responses["simfin"], jpm_responses["simfin_shares"]
    )

    assert rows[QUARTER_END] == {
        "revenue": expected,
        "weightedAverageShsOutDil": DILUTED_SHARES,
        "epsDiluted": 7.85205,
        "quarter": "Q2",
    }
