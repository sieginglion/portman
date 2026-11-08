import asyncio
import math
from unittest.mock import ANY, AsyncMock, patch

import pandas as pd
import pytest
from httpx import HTTPStatusError, Request, Response

from backend import valuation


def sec_frame(rows):
    df = pd.DataFrame(rows, columns=valuation.SEC_DEDUPE_COLS)
    for column in ("filed", "start", "end"):
        df[column] = pd.to_datetime(df[column])
    return df


def selected_sources(*names: str):
    source_by_name = {
        source.name: source for source in valuation.US_INCOME_STATEMENT_SOURCES
    }
    return tuple(source_by_name[name] for name in names)


def patch_xps_diagnostics():
    return patch.object(valuation, "_xps_diagnostics", valuation.new_xps_diagnostics())


def aligned_quarter(fields):
    return valuation.AlignedQuarter(fields=fields)


class TestDateMatching:
    def test_select_closest_date_key_uses_thirty_day_limit_and_stable_tiebreaking(
        self,
    ):
        cases = (
            ("2025-03-31", ["2025-03-31"], "2025-03-31"),
            ("2025-04-06", ["2025-03-31"], "2025-03-31"),
            ("2025-04-07", ["2025-03-31"], "2025-03-31"),
            ("2025-04-13", ["2025-03-31"], "2025-03-31"),
            ("2025-03-18", ["2025-03-31"], "2025-03-31"),
            ("2025-04-14", ["2025-03-31"], "2025-03-31"),
            ("2025-03-17", ["2025-03-31"], "2025-03-31"),
            ("2025-04-29", ["2025-03-31"], "2025-03-31"),
            ("2025-03-02", ["2025-03-31"], "2025-03-31"),
            ("2025-04-30", ["2025-03-31"], None),
            ("2025-03-01", ["2025-03-31"], None),
            ("2025-05-01", ["2025-03-31"], None),
            ("2025-02-28", ["2025-03-31"], None),
            ("2025-04-04", ["2025-03-31", "2025-04-05"], "2025-04-05"),
            ("2025-04-03", ["2025-04-05", "2025-04-01"], "2025-04-01"),
        )

        for target_date, date_keys, expected in cases:
            assert valuation.select_closest_date_key(target_date, date_keys) == expected

    def test_eodhd_balance_sheet_lookup_uses_nearby_dates_only(self):
        row = {"commonStockSharesOutstanding": "123"}

        assert (
            valuation.select_eodhd_balance_sheet_row("2025-03-31", {"2025-04-29": row})
            is row
        )
        assert (
            valuation.select_eodhd_balance_sheet_row("2025-03-31", {"2025-04-30": row})
            is None
        )


class TestSecValuation:
    def test_source_diffs_reject_nonfinite_values(self):
        assert valuation.source_log_diff(math.inf, 1) == math.inf
        assert valuation.source_log_diff(1, math.nan) == math.inf

    def test_eps_consensus_rejects_nonfinite_values(self):
        assert not valuation.field_has_consensus(valuation.EPS_XPS_FIELD, math.nan, 1)
        assert not valuation.field_has_consensus(valuation.EPS_XPS_FIELD, math.inf, 1)

    def test_has_source_field_value_rejects_nonfinite_values(self):
        assert valuation.has_source_field_value(1)
        assert not valuation.has_source_field_value(None)
        assert not valuation.has_source_field_value(math.nan)
        assert not valuation.has_source_field_value(math.inf)
        assert not valuation.has_source_field_value(-math.inf)

    def test_source_log_diff_handles_extreme_finite_values(self):
        assert valuation.source_log_diff(1e308, 1e-308) == pytest.approx(
            616 * math.log(10)
        )

    def test_source_log_diff_handles_negative_values(self):
        assert valuation.source_log_diff(-100, -102) == pytest.approx(math.log(1.02))
        assert valuation.source_log_diff(-1, 1) == math.inf

    def test_format_source_log_value_treats_nan_as_missing(self):
        assert valuation.format_source_log_value(math.nan) == "missing"

    def test_consensus_helpers_resolve_agreeing_sources(self):
        source_values = {"fmp": 100, "finnhub": 102, "sec": None}

        values = valuation.usable_source_values(source_values)
        groups = valuation.build_connected_consensus_groups("revenue", values)
        group = valuation.choose_consensus_group(groups)

        assert values == [("fmp", 100), ("finnhub", 102)]
        assert group == (("fmp", 100), ("finnhub", 102))
        assert valuation.resolve_source_consensus(
            "revenue", source_values
        ) == valuation.Consensus(101, ("fmp", "finnhub"))

    def test_usable_source_values_can_exclude_sec(self):
        source_values = {"fmp": 100, "finnhub": 102, "sec": 101}

        assert valuation.usable_source_values(source_values, include_sec=False) == [
            ("fmp", 100),
            ("finnhub", 102),
        ]

    @pytest.mark.parametrize("second_value", [None, math.nan, math.inf])
    def test_latest_quarter_ignores_unusable_second_source(self, second_value):
        quarters = {
            "2025-03-31": valuation.resolve_us_quarter_consensus(
                aligned_quarter({"revenue": {"fmp": 100, "finnhub": second_value}}),
                ["revenue"],
            )
        }

        assert (
            valuation.drop_incomplete_latest_us_quarter("AAPL", quarters, ["revenue"])
            == {}
        )

    def test_latest_quarter_fallback_does_not_skip_older_unsupported_quarters(self):
        quarters = {
            "2025-03-31": {"revenue": None},
            "2025-06-30": {"revenue": None},
        }

        eligible = valuation.drop_incomplete_latest_us_quarter(
            "AAPL", quarters, ["revenue"]
        )

        assert list(eligible) == ["2025-03-31"]
        assert list(quarters) == ["2025-03-31", "2025-06-30"]

    @pytest.mark.parametrize(
        "source_values",
        [
            {"fmp": 100, "finnhub": 200},
            {"fmp": 100, "finnhub": 100, "massive": 200, "sec": 200},
        ],
    )
    def test_latest_quarter_fallback_does_not_skip_older_consensus_failures(
        self, source_values
    ):
        with patch.object(
            valuation,
            "ENABLED_US_INCOME_STATEMENT_SOURCES",
            selected_sources("fmp", "massive", "finnhub"),
        ):
            quarters = {
                date: valuation.resolve_us_quarter_consensus(
                    aligned_quarter({"revenue": dict(source_values)}),
                    ["revenue"],
                )
                for date in ("2025-03-31", "2025-06-30")
            }
            eligible = valuation.drop_incomplete_latest_us_quarter(
                "AAPL", quarters, ["revenue"]
            )

        assert list(eligible) == ["2025-03-31"]
        assert list(quarters) == ["2025-03-31", "2025-06-30"]

    def test_configured_source_order_drives_alignment_and_consensus(self):
        source_rows = {
            "fmp": {"2025-03-31": {"revenue": 100}},
            "finnhub": {"2025-04-05": {"revenue": 102}},
        }
        with patch.object(
            valuation,
            "ENABLED_US_INCOME_STATEMENT_SOURCES",
            selected_sources("finnhub", "fmp"),
        ):
            aligned_quarters = valuation.build_aligned_source_quarters(source_rows)
            consensus = valuation.resolve_source_consensus(
                "revenue", {"fmp": 100, "finnhub": 102}
            )

        assert list(aligned_quarters) == ["2025-04-05"]
        assert aligned_quarters["2025-04-05"].fields == {
            "revenue": {"finnhub": 102, "fmp": 100}
        }
        assert consensus == valuation.Consensus(101, ("finnhub", "fmp"))

    def test_consensus_groups_preserve_supplied_value_order(self):
        values = [("finnhub", 102), ("fmp", 100)]

        assert valuation.build_connected_consensus_groups("revenue", values) == [
            (("finnhub", 102), ("fmp", 100))
        ]

    def test_consensus_helpers_reject_disagreeing_sources(self):
        source_values = {"fmp": 100, "finnhub": 120}

        values = valuation.usable_source_values(source_values)

        assert valuation.build_connected_consensus_groups("revenue", values) == []
        assert valuation.choose_consensus_group([]) is None
        assert valuation.resolve_source_consensus("revenue", source_values) is None

    def test_consensus_helpers_keep_transitive_consensus_groups(self):
        source_values = {"fmp": 100, "finnhub": 106, "sec": 112}

        assert valuation.resolve_source_consensus(
            "revenue", source_values
        ) == valuation.Consensus(106, ("fmp", "finnhub", "sec"))

    def test_consensus_helpers_use_a_single_sec_revenue_value(self):
        source_values = {
            "fmp": 100,
            "sec": 101,
        }

        assert valuation.resolve_source_consensus(
            "revenue", source_values
        ) == valuation.Consensus(100.5, ("fmp", "sec"))

    def test_choose_consensus_group_rejects_tie_with_sec(self):
        groups = [
            (("fmp", 100), ("finnhub", 100)),
            (("massive", 200), ("sec", 200)),
        ]

        assert valuation.choose_consensus_group(groups) is None

    def test_choose_consensus_group_rejects_tie_without_sec(self):
        groups = [
            (("fmp", 100), ("finnhub", 100)),
            (("massive", 200), ("eodhd", 200)),
        ]

        assert valuation.choose_consensus_group(groups) is None

    def test_consensus_helpers_apply_eps_absolute_tolerance(self):
        source_values = {"fmp": 0.001, "finnhub": -0.01}

        consensus = valuation.resolve_source_consensus("epsDiluted", source_values)

        assert consensus is not None
        assert consensus.value == pytest.approx(-0.0045)
        assert consensus.sources == ("fmp", "finnhub")

    def test_eps_consensus_falls_back_to_relative_tolerance(self):
        assert valuation.field_has_consensus("epsDiluted", 1, 1.03)

    def test_diagnostics_reports_per_vendor_quarter_counts(self):
        def row(fmp, finnhub):
            return aligned_quarter(
                {
                    field: {"fmp": fmp, "finnhub": finnhub}
                    for field in valuation.ALL_XPS_FIELDS
                }
            )

        rows = {
            "2025-03-31": row(100, 100),
            "2025-06-30": row(100, None),
            "2025-09-30": row(100, None),
            "2025-12-31": row(None, None),
        }
        with patch_xps_diagnostics():
            valuation.record_xps_diagnostics("QUARTER-TEST", rows)
            diagnostics = valuation.get_xps_diagnostics()

        assert diagnostics["total_quarters"] == 3
        revenue = diagnostics["coverage"]["revenue"]
        assert "sec" not in revenue
        assert set(revenue) == set(valuation.us_income_statement_source_order())
        assert revenue["fmp"] == 3
        assert revenue["finnhub"] == 1
        assert diagnostics["coverage"]["weightedAverageShsOutDil"] == revenue
        assert diagnostics["coverage"]["epsDiluted"] == revenue
        assert diagnostics["agreement"]["revenue"]["fmp:finnhub"] == 1
        assert diagnostics["agreement"]["weightedAverageShsOutDil"]["fmp:finnhub"] == 1
        assert diagnostics["agreement"]["epsDiluted"]["fmp:finnhub"] == 1

    def test_quarter_counts_valid_values(self):
        with patch_xps_diagnostics():
            valuation.record_xps_diagnostics(
                "VALID-VALUE-TEST",
                {
                    "2025-03-31": aligned_quarter(
                        {"revenue": {"fmp": 100, "finnhub": None}}
                    )
                },
            )
            diagnostics = valuation.get_xps_diagnostics()

        assert diagnostics["total_quarters"] == 1
        revenue = diagnostics["coverage"]["revenue"]
        assert revenue["fmp"] == 1
        assert revenue["finnhub"] == 0
        assert diagnostics["coverage"]["weightedAverageShsOutDil"]["fmp"] == 0
        assert diagnostics["coverage"]["epsDiluted"]["fmp"] == 0
        assert all(count == 0 for count in diagnostics["agreement"]["revenue"].values())

    def test_diagnostics_counts_each_directly_agreeing_pair_once(self):
        rows = {
            "2025-03-31": aligned_quarter(
                {"revenue": {"fmp": 100, "massive": 104, "finnhub": 108}}
            )
        }
        with (
            patch.object(
                valuation,
                "ENABLED_US_INCOME_STATEMENT_SOURCES",
                selected_sources("fmp", "massive", "finnhub"),
            ),
            patch_xps_diagnostics(),
        ):
            valuation.record_xps_diagnostics("PAIR-TEST", rows)
            diagnostics = valuation.get_xps_diagnostics()

        assert diagnostics["agreement"]["revenue"] == {
            "fmp:massive": 1,
            "fmp:finnhub": 0,
            "massive:finnhub": 1,
        }
        assert "sec" not in diagnostics["agreement"]["revenue"]

    def test_diagnostics_excludes_present_sec_values_from_peer_pairs(self):
        rows = {
            "2025-03-31": aligned_quarter(
                {"revenue": {"fmp": 100, "finnhub": 100, "sec": 100}}
            )
        }
        with (
            patch.object(
                valuation,
                "ENABLED_US_INCOME_STATEMENT_SOURCES",
                selected_sources("fmp", "finnhub"),
            ),
            patch_xps_diagnostics(),
        ):
            valuation.record_xps_diagnostics("SEC-EXCLUSION-TEST", rows)
            diagnostics = valuation.get_xps_diagnostics()

        assert diagnostics["agreement"]["revenue"] == {"fmp:finnhub": 1}

    def test_diagnostics_deduplicates_quarters_and_pair_counts(self):
        rows = {
            "2025-03-31": aligned_quarter({"revenue": {"fmp": 100, "finnhub": 100}})
        }
        with (
            patch.object(
                valuation,
                "ENABLED_US_INCOME_STATEMENT_SOURCES",
                selected_sources("fmp", "finnhub"),
            ),
            patch_xps_diagnostics(),
        ):
            valuation.record_xps_diagnostics("DEDUP-TEST", rows)
            valuation.record_xps_diagnostics("DEDUP-TEST", rows)
            diagnostics = valuation.get_xps_diagnostics()

        assert diagnostics["total_quarters"] == 1
        assert diagnostics["coverage"]["revenue"] == {"fmp": 1, "finnhub": 1}
        assert diagnostics["coverage"]["weightedAverageShsOutDil"] == {
            "fmp": 0,
            "finnhub": 0,
        }
        assert diagnostics["coverage"]["epsDiluted"] == {"fmp": 0, "finnhub": 0}
        assert diagnostics["agreement"]["revenue"] == {"fmp:finnhub": 1}

    def test_diagnostics_skips_request_that_falls_short_after_latest_drop(self):
        def row(revenue):
            return {
                "revenue": revenue,
                "weightedAverageShsOutDil": 10,
                "epsDiluted": revenue / 100,
            }

        source_rows = {
            "fmp": {
                "2025-03-31": row(100),
                "2025-06-30": row(110),
                "2025-09-30": row(120),
                "2025-12-31": row(130),
            },
            "finnhub": {
                "2025-03-31": row(100),
                "2025-06-30": row(110),
                "2025-09-30": row(120),
            },
        }
        diagnostics_state = valuation.new_xps_diagnostics()
        with (
            patch.object(valuation, "_xps_diagnostics", diagnostics_state),
            patch.object(valuation.shared, "ENABLE_XPS_DIAGNOSTICS", True),
            patch.object(valuation, "add_sec_reference_values", new=AsyncMock()),
            pytest.raises(ValueError, match="need 4 aligned quarters, found 3"),
        ):
            asyncio.run(
                valuation.resolve_us_income_statement_quarters(
                    "SPCX", source_rows, periods=4
                )
            )

        assert diagnostics_state.seen == set()
        assert diagnostics_state.coverage["revenue"]["finnhub"] == 0

    def test_resolve_us_income_statement_quarters_accepts_source_rows(self):
        source_rows = {
            # Insertion order intentionally differs from the source registry.
            "finnhub": {
                "2025-04-05": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 10,
                    "epsDiluted": 1,
                }
            },
            "fmp": {
                "2025-03-31": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 10,
                    "epsDiluted": 1,
                }
            },
        }

        with patch.object(valuation, "add_sec_reference_values", new=AsyncMock()):
            resolved = asyncio.run(
                valuation.resolve_us_income_statement_quarters("AAPL", source_rows, 1)
            )

        assert resolved == {
            "rps": {"2025-03-31": {"revenue": 100, "weightedAverageShsOutDil": 10}},
            "eps": {"2025-03-31": {"epsDiluted": 1}},
        }

    def test_resolve_us_income_statement_quarters_allows_missing_eps(self):
        source_rows = {
            "fmp": {
                "2025-03-31": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 10,
                }
            },
            "finnhub": {
                "2025-03-31": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 10,
                }
            },
        }

        with (
            patch.object(valuation.shared, "ENABLE_SEC_REFERENCE", True),
            patch.object(valuation.shared, "ENABLE_XPS_DIAGNOSTICS", True),
            patch.object(
                valuation, "add_sec_reference_values", new=AsyncMock()
            ) as add_sec_values,
            patch.object(valuation, "record_xps_diagnostics") as diagnostics,
        ):
            resolved = asyncio.run(
                valuation.resolve_us_income_statement_quarters(
                    "AAPL", source_rows, periods=1
                )
            )

        add_sec_values.assert_awaited_once_with(
            "AAPL",
            ANY,
            ["revenue", "weightedAverageShsOutDil", "epsDiluted"],
        )
        diagnostics.assert_called_once_with("AAPL", ANY)
        assert resolved == {
            "rps": {"2025-03-31": {"revenue": 100, "weightedAverageShsOutDil": 10}}
        }

    def test_resolve_us_income_statement_quarters_skips_diagnostics_when_disabled(
        self,
    ):
        source_rows = {
            "fmp": {
                "2025-03-31": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 10,
                    "epsDiluted": 1,
                }
            },
            "finnhub": {
                "2025-03-31": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 10,
                    "epsDiluted": 1,
                }
            },
        }

        with (
            patch.object(valuation.shared, "ENABLE_XPS_DIAGNOSTICS", False),
            patch.object(valuation, "add_sec_reference_values", new=AsyncMock()),
            patch.object(valuation, "record_xps_diagnostics") as diagnostics,
        ):
            asyncio.run(
                valuation.resolve_us_income_statement_quarters(
                    "AAPL", source_rows, periods=1
                )
            )

        diagnostics.assert_not_called()

    def test_resolve_us_income_statement_quarters_skips_sec_when_disabled(self):
        source_rows = {
            "fmp": {
                "2025-03-31": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 10,
                }
            },
            "finnhub": {
                "2025-03-31": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 10,
                }
            },
        }

        with (
            patch.object(valuation.shared, "ENABLE_SEC_REFERENCE", False),
            patch.object(
                valuation, "add_sec_reference_values", new=AsyncMock()
            ) as add_sec_values,
        ):
            resolved = asyncio.run(
                valuation.resolve_us_income_statement_quarters(
                    "AAPL", source_rows, periods=1
                )
            )

        add_sec_values.assert_not_awaited()
        assert resolved == {
            "rps": {"2025-03-31": {"revenue": 100, "weightedAverageShsOutDil": 10}}
        }

    def test_resolve_us_income_statement_quarters_drops_latest_single_source_row(
        self,
    ):
        source_rows = {
            "fmp": {
                "2025-03-31": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 10,
                    "epsDiluted": 1,
                },
                "2025-06-30": {
                    "revenue": 120,
                    "weightedAverageShsOutDil": 10,
                    "epsDiluted": 1.2,
                },
            },
            "finnhub": {
                "2025-04-05": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 10,
                    "epsDiluted": 1,
                }
            },
        }

        with (
            patch.object(valuation.shared, "ENABLE_SEC_REFERENCE", True),
            patch.object(
                valuation, "add_sec_reference_values", new=AsyncMock()
            ) as add_sec_values,
        ):
            resolved = asyncio.run(
                valuation.resolve_us_income_statement_quarters(
                    "AAPL", source_rows, periods=1
                )
            )

        add_sec_values.assert_awaited_once()
        assert resolved == {
            "rps": {"2025-03-31": {"revenue": 100, "weightedAverageShsOutDil": 10}},
            "eps": {"2025-03-31": {"epsDiluted": 1}},
        }

    def test_resolve_us_income_statement_quarters_merges_sec_before_dropping_latest(
        self,
    ):
        source_rows = {
            "fmp": {
                "2025-06-30": {
                    "revenue": 120,
                    "weightedAverageShsOutDil": 10,
                    "epsDiluted": 1.2,
                }
            },
            "finnhub": {"2025-06-30": {"revenue": 121}},
        }

        async def add_sec_fields(symbol, aligned_quarters, required_fields):
            assert symbol == "AAPL"
            assert required_fields == [
                "revenue",
                "weightedAverageShsOutDil",
                "epsDiluted",
            ]
            latest_quarter = aligned_quarters["2025-06-30"]
            latest_quarter.fields["weightedAverageShsOutDil"]["sec"] = 10
            latest_quarter.fields["epsDiluted"]["sec"] = 1.2

        with (
            patch.object(valuation.shared, "ENABLE_SEC_REFERENCE", True),
            patch.object(
                valuation,
                "add_sec_reference_values",
                new=AsyncMock(side_effect=add_sec_fields),
            ) as add_sec_values,
        ):
            resolved = asyncio.run(
                valuation.resolve_us_income_statement_quarters(
                    "AAPL", source_rows, periods=1
                )
            )

        add_sec_values.assert_awaited_once()
        assert resolved == {
            "rps": {"2025-06-30": {"revenue": 120.5, "weightedAverageShsOutDil": 10}},
            "eps": {"2025-06-30": {"epsDiluted": 1.2}},
        }

    def test_sec_consensus_keeps_latest_quarter_despite_peer_disagreement(self):
        rows = {
            date: {
                "revenue": 100,
                "weightedAverageShsOutDil": 10,
                "epsDiluted": 1,
            }
            for date in ("2025-03-31", "2025-06-30")
        }
        peer_rows = {date: dict(row) for date, row in rows.items()}
        peer_rows["2025-06-30"]["revenue"] = 200

        async def add_sec_fields(symbol, aligned_quarters, required_fields):
            aligned_quarters["2025-06-30"].fields["revenue"]["sec"] = 100

        with (
            patch.object(
                valuation,
                "ENABLED_US_INCOME_STATEMENT_SOURCES",
                selected_sources("fmp", "finnhub"),
            ),
            patch.object(valuation.shared, "ENABLE_SEC_REFERENCE", True),
            patch.object(
                valuation,
                "add_sec_reference_values",
                new=AsyncMock(side_effect=add_sec_fields),
            ),
        ):
            resolved = asyncio.run(
                valuation.resolve_us_income_statement_quarters(
                    "AAPL",
                    {"fmp": rows, "finnhub": peer_rows},
                    periods=1,
                )
            )

        assert resolved == {
            "rps": {"2025-06-30": {"revenue": 100, "weightedAverageShsOutDil": 10}},
            "eps": {"2025-06-30": {"epsDiluted": 1}},
        }

    @pytest.mark.parametrize("peer_value", [None, 1000])
    @pytest.mark.parametrize(
        "missing_fields",
        [
            (),
            ("revenue",),
            ("weightedAverageShsOutDil",),
            valuation.BASE_XPS_FIELDS,
            ("epsDiluted",),
        ],
    )
    def test_fetch_xps_uses_previous_quarters_when_latest_lacks_consensus(
        self, missing_fields: tuple[str, ...], peer_value
    ):
        dates = pd.date_range("2024-03-31", periods=6, freq="QE")
        fmp_rows: valuation.SourceIncomeStatementRows = {
            date.strftime("%Y-%m-%d"): {
                "revenue": 100 * (index + 1),
                "weightedAverageShsOutDil": 100,
                "epsDiluted": (index + 1) / 10,
            }
            for index, date in enumerate(dates)
        }
        finnhub_rows: valuation.SourceIncomeStatementRows = {
            date: dict(row) for date, row in fmp_rows.items()
        }
        latest_date = dates[-1].strftime("%Y-%m-%d")
        if not missing_fields:
            finnhub_rows.pop(latest_date)
        else:
            for field in missing_fields:
                finnhub_rows[latest_date][field] = peer_value
        fetch_sources = AsyncMock(
            return_value={"fmp": fmp_rows, "finnhub": finnhub_rows}
        )
        diagnostics = valuation.new_xps_diagnostics()

        with (
            patch.object(
                valuation,
                "ENABLED_US_INCOME_STATEMENT_SOURCES",
                selected_sources("fmp", "finnhub"),
            ),
            patch.object(valuation.shared, "ENABLE_SEC_REFERENCE", False),
            patch.object(valuation.shared, "ENABLE_XPS_DIAGNOSTICS", True),
            patch.object(valuation, "_xps_diagnostics", diagnostics),
            patch.object(valuation, "fetch_us_income_statement_sources", fetch_sources),
        ):
            frame = asyncio.run(valuation.fetch_xps("u", "PGR", q=1))

        fetch_sources.assert_awaited_once_with("PGR", 6)
        rps_dropped = not missing_fields or bool(
            set(missing_fields) & set(valuation.BASE_XPS_FIELDS)
        )
        rps = frame["rps"]
        expected_dates = ["2025-01-01", "2025-04-01", "2025-07-01"]
        assert pd.DatetimeIndex(rps.index).strftime("%Y-%m-%d").tolist() == (
            expected_dates[:2] if rps_dropped else expected_dates[1:]
        )
        assert rps.tolist() == pytest.approx([10, 14] if rps_dropped else [14, 18])
        eps_dropped = not missing_fields or "epsDiluted" in missing_fields
        eps = frame["eps"]
        assert pd.DatetimeIndex(eps.index).strftime("%Y-%m-%d").tolist() == (
            expected_dates[:2] if eps_dropped else expected_dates[1:]
        )
        assert eps.tolist() == pytest.approx([1, 1.4] if eps_dropped else [1.4, 1.8])
        different_windows = rps_dropped != eps_dropped
        assert len(diagnostics.seen) == (6 if different_windows else 5)
        assert (("PGR", latest_date) in diagnostics.seen) == (
            not rps_dropped or not eps_dropped
        )

    @pytest.mark.parametrize("latest_also_invalid", [False, True])
    @pytest.mark.parametrize("peer_value", [None, 1000])
    def test_fetch_xps_rejects_older_failure_even_with_spare_history(
        self, latest_also_invalid, peer_value
    ):
        dates = pd.date_range("2024-03-31", periods=6, freq="QE").strftime("%Y-%m-%d")
        rows = {
            date: {
                "revenue": 100,
                "weightedAverageShsOutDil": 10,
                "epsDiluted": 1,
            }
            for date in dates
        }
        peer_rows = {date: dict(row) for date, row in rows.items()}
        bad_dates = dates[-2:] if latest_also_invalid else dates[-2:-1]
        for date in bad_dates:
            peer_rows[date]["revenue"] = peer_value
            peer_rows[date]["epsDiluted"] = peer_value

        with (
            patch.object(
                valuation,
                "ENABLED_US_INCOME_STATEMENT_SOURCES",
                selected_sources("fmp", "finnhub"),
            ),
            patch.object(valuation.shared, "ENABLE_SEC_REFERENCE", False),
            patch.object(
                valuation,
                "fetch_us_income_statement_sources",
                new=AsyncMock(return_value={"fmp": rows, "finnhub": peer_rows}),
            ),
            pytest.raises(
                ValueError, match="neither a complete RPS nor EPS series is available"
            ),
        ):
            asyncio.run(valuation.fetch_xps("u", "AAPL", q=1))

    @pytest.mark.parametrize(
        ("missing_field", "expected_column"),
        [
            ("revenue", "eps"),
            ("weightedAverageShsOutDil", "eps"),
            ("epsDiluted", "rps"),
        ],
    )
    @pytest.mark.parametrize("peer_value", [None, 1000])
    @pytest.mark.parametrize("bad_date", ["2025-09-30", "2025-12-31"])
    def test_fetch_xps_keeps_other_metric_when_one_history_is_incomplete(
        self, missing_field, expected_column, peer_value, bad_date
    ):
        rows: valuation.SourceIncomeStatementRows = {
            date.strftime("%Y-%m-%d"): {
                "revenue": 100,
                "weightedAverageShsOutDil": 10,
                "epsDiluted": 1,
            }
            for date in pd.date_range("2024-12-31", periods=5, freq="QE")
        }
        peer_rows: valuation.SourceIncomeStatementRows = {
            date: dict(row) for date, row in rows.items()
        }
        peer_rows[bad_date][missing_field] = peer_value
        with (
            patch.object(valuation.shared, "ENABLE_SEC_REFERENCE", False),
            patch.object(
                valuation,
                "fetch_us_income_statement_sources",
                new=AsyncMock(return_value={"fmp": rows, "finnhub": peer_rows}),
            ),
        ):
            frame = asyncio.run(valuation.fetch_xps("u", "AAPL", q=1))

        assert list(frame) == [expected_column]
        assert pd.DatetimeIndex(frame[expected_column].index).strftime(
            "%Y-%m-%d"
        ).tolist() == ["2025-10-01", "2026-01-01"]
        assert (
            frame[expected_column].tolist()
            == [4 if expected_column == "eps" else 40] * 2
        )

    def test_resolve_us_income_statement_quarters_records_selected_quarters_only(
        self,
    ):
        def row(revenue):
            return {
                "revenue": revenue,
                "weightedAverageShsOutDil": 10,
                "epsDiluted": revenue / 100,
            }

        source_rows = {
            "fmp": {
                "2025-03-31": row(100),
                "2025-06-30": row(110),
            },
            "finnhub": {
                "2025-03-31": row(200),
                "2025-06-30": row(110),
            },
        }
        diagnostics_state = valuation.new_xps_diagnostics()
        with (
            patch.object(valuation, "_xps_diagnostics", diagnostics_state),
            patch.object(valuation.shared, "ENABLE_XPS_DIAGNOSTICS", True),
            patch.object(valuation, "add_sec_reference_values", new=AsyncMock()),
            patch.object(valuation.logger, "warning") as warning,
        ):
            resolved = asyncio.run(
                valuation.resolve_us_income_statement_quarters(
                    "AAPL", source_rows, periods=1
                )
            )

        assert list(resolved["rps"]) == ["2025-06-30"]
        assert list(resolved["eps"]) == ["2025-06-30"]
        assert diagnostics_state.seen == {("AAPL", "2025-06-30")}
        warning.assert_not_called()

    @pytest.mark.parametrize("reverse_groups", [False, True])
    def test_overlapping_metric_groups_keep_independent_windows(self, reverse_groups):
        dates = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]
        rows = {
            date: {"revenue": 100 * index, "weightedAverageShsOutDil": 10}
            for index, date in enumerate(dates, start=1)
        }
        peer_rows = {
            date: {**row, "revenue": row["revenue"] + 2} for date, row in rows.items()
        }
        # Only RPS must fall back; its older selected revenue stays unresolved.
        peer_rows[dates[-1]]["weightedAverageShsOutDil"] = None
        peer_rows[dates[1]]["revenue"] = 1000
        groups = {"revenue": ("revenue",), "rps": valuation.BASE_XPS_FIELDS}
        if reverse_groups:
            groups = dict(reversed(groups.items()))
        diagnostics_state = valuation.new_xps_diagnostics()
        with (
            patch.object(
                valuation,
                "ENABLED_US_INCOME_STATEMENT_SOURCES",
                selected_sources("fmp", "finnhub"),
            ),
            patch.object(valuation.shared, "ENABLE_SEC_REFERENCE", False),
            patch.object(valuation.shared, "ENABLE_XPS_DIAGNOSTICS", True),
            patch.object(valuation, "_xps_diagnostics", diagnostics_state),
            patch.object(
                valuation,
                "resolve_source_consensus",
                wraps=valuation.resolve_source_consensus,
            ) as consensus,
            patch.object(valuation.logger, "warning") as warning,
        ):
            resolved = asyncio.run(
                valuation.resolve_us_income_statement_quarters(
                    "AAPL", {"fmp": rows, "finnhub": peer_rows}, 2, field_groups=groups
                )
            )

        assert resolved == {
            "revenue": {
                dates[2]: {"revenue": 301},
                dates[3]: {"revenue": 401},
            },
            "rps": {
                dates[1]: {"revenue": None, "weightedAverageShsOutDil": 10},
                dates[2]: {"revenue": 301, "weightedAverageShsOutDil": 10},
            },
        }
        # Shared fields should not repeat consensus work for each metric.
        assert consensus.call_count == 2 * len(dates)
        assert sum(
            call.args[0] == "revenue" for call in consensus.call_args_list
        ) == len(dates)
        assert diagnostics_state.seen == {("AAPL", date) for date in dates[1:]}
        rendered_logs = [
            call.args[0].format(*call.args[1:]) for call in warning.call_args_list
        ]
        assert len(rendered_logs) == 2
        assert any(
            "Dropping latest AAPL quarter 2025-12-31" in log
            and "weightedAverageShsOutDil" in log
            for log in rendered_logs
        )
        assert any(
            "No consensus for AAPL quarter 2025-06-30 field=revenue" in log
            for log in rendered_logs
        )

    def test_us_growth_groups_resolve_without_diluted_shares(self):
        dates = ["2025-03-31", "2025-06-30", "2025-09-30"]
        rows = {
            date: {"revenue": 100 * index, "epsDiluted": index}
            for index, date in enumerate(dates, start=1)
        }
        peer_rows = {
            date: {"revenue": row["revenue"] + 2, "epsDiluted": row["epsDiluted"]}
            for date, row in rows.items()
        }
        peer_rows[dates[-1]]["epsDiluted"] = None
        with (
            patch.object(
                valuation,
                "ENABLED_US_INCOME_STATEMENT_SOURCES",
                selected_sources("fmp", "finnhub"),
            ),
            patch.object(valuation.shared, "ENABLE_SEC_REFERENCE", False),
            patch.object(valuation.shared, "ENABLE_XPS_DIAGNOSTICS", False),
            patch.object(
                valuation,
                "fetch_us_income_statement_sources",
                new=AsyncMock(return_value={"fmp": rows, "finnhub": peer_rows}),
            ) as fetch_sources,
        ):
            resolved = asyncio.run(
                valuation.fetch_resolved_income_statement_quarters(
                    "u", "AAPL", 2, field_groups=valuation.GROWTH_FIELD_GROUPS
                )
            )

        fetch_sources.assert_awaited_once_with("AAPL", 3)
        assert resolved == {
            "revenue": {
                dates[1]: {"revenue": 201},
                dates[2]: {"revenue": 301},
            },
            "eps": {
                dates[0]: {"epsDiluted": 1},
                dates[1]: {"epsDiluted": 2},
            },
        }

    def test_extra_single_source_quarter_outside_window_does_not_warn(self):
        dates = pd.date_range("2024-06-30", periods=10, freq="QE").strftime("%Y-%m-%d")
        rows = {
            date: {"revenue": 100, "weightedAverageShsOutDil": 10, "epsDiluted": 1}
            for date in dates
        }
        # Tiingo lags one quarter, so its nine-quarter response starts earlier.
        source_rows = {
            "fmp": {date: rows[date] for date in dates[1:]},
            "finnhub": {date: rows[date] for date in dates[1:]},
            "tiingo": {date: rows[date] for date in dates[:-1]},
        }
        with (
            patch.object(
                valuation,
                "ENABLED_US_INCOME_STATEMENT_SOURCES",
                selected_sources("fmp", "finnhub", "tiingo"),
            ),
            patch.object(valuation.shared, "ENABLE_SEC_REFERENCE", False),
            patch.object(valuation.shared, "ENABLE_XPS_DIAGNOSTICS", False),
            patch.object(valuation.logger, "warning") as warning,
        ):
            resolved = asyncio.run(
                valuation.resolve_us_income_statement_quarters("NFLX", source_rows, 8)
            )

        assert list(resolved["rps"]) == list(dates[-8:])
        assert list(resolved["eps"]) == list(dates[-8:])
        warning.assert_not_called()

    @pytest.mark.parametrize(
        ("fallback_field", "fallback_column"),
        [("revenue", "rps"), ("epsDiluted", "eps")],
    )
    def test_consensus_warnings_follow_each_metrics_selected_window(
        self, fallback_field, fallback_column
    ):
        dates = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]
        rows = {
            date: {"revenue": 100, "weightedAverageShsOutDil": 10, "epsDiluted": 1}
            for date in dates
        }
        peer_rows = {date: dict(row) for date, row in rows.items()}
        peer_rows[dates[1]].update(revenue=200, epsDiluted=2)
        peer_rows[dates[-1]][fallback_field] = None
        with (
            patch.object(
                valuation,
                "ENABLED_US_INCOME_STATEMENT_SOURCES",
                selected_sources("fmp", "finnhub"),
            ),
            patch.object(valuation.shared, "ENABLE_SEC_REFERENCE", False),
            patch.object(valuation.shared, "ENABLE_XPS_DIAGNOSTICS", False),
            patch.object(valuation.logger, "warning") as warning,
        ):
            resolved = asyncio.run(
                valuation.resolve_us_income_statement_quarters(
                    "AAPL", {"fmp": rows, "finnhub": peer_rows}, periods=2
                )
            )

        other_column = "eps" if fallback_column == "rps" else "rps"
        assert list(resolved[fallback_column]) == dates[1:3]
        assert list(resolved[other_column]) == dates[2:]
        assert resolved[fallback_column][dates[1]][fallback_field] is None
        rendered_logs = [
            call.args[0].format(*call.args[1:]) for call in warning.call_args_list
        ]
        consensus_logs = [log for log in rendered_logs if "No consensus" in log]
        assert len(consensus_logs) == 1
        assert f"quarter {dates[1]} field={fallback_field}" in consensus_logs[0]
        assert any(
            "Dropping latest AAPL quarter 2025-12-31" in log for log in rendered_logs
        )

    def test_older_revenue_consensus_failure_stays_in_its_quarter(self):
        source_rows = {
            "fmp": {
                "2025-03-31": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 10,
                    "epsDiluted": 1,
                },
                "2025-06-30": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 10,
                    "epsDiluted": 1,
                },
            },
            "finnhub": {
                "2025-03-31": {
                    "revenue": 120,
                    "weightedAverageShsOutDil": 10,
                    "epsDiluted": 1,
                },
                "2025-06-30": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 10,
                    "epsDiluted": 1,
                },
            },
        }

        with (
            patch.object(
                valuation,
                "ENABLED_US_INCOME_STATEMENT_SOURCES",
                selected_sources("fmp", "finnhub"),
            ),
            patch.object(valuation, "add_sec_reference_values", new=AsyncMock()),
            patch.object(valuation.logger, "warning") as warning,
        ):
            resolved = asyncio.run(
                valuation.resolve_us_income_statement_quarters(
                    "AAPL", source_rows, periods=2
                )
            )

        assert [quarter["revenue"] for quarter in resolved["rps"].values()] == [
            None,
            100,
        ]
        assert [
            quarter["weightedAverageShsOutDil"] for quarter in resolved["rps"].values()
        ] == [10, 10]
        rendered_logs = [
            call.args[0].format(*call.args[1:]) for call in warning.call_args_list
        ]
        failure_log = next(log for log in rendered_logs if "field=revenue" in log)
        assert "AAPL quarter 2025-03-31" in failure_log
        assert "FMP      date=2025-03-31 value=100" in failure_log
        assert "Finnhub  date=2025-03-31 value=120" in failure_log
        assert "SEC      date=2025-03-31 value=missing" in failure_log

    def test_older_eps_consensus_failure_stays_in_its_quarter(self):
        source_rows = {
            "fmp": {
                "2025-03-31": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 10,
                    "epsDiluted": 1,
                },
                "2025-06-30": {
                    "revenue": 110,
                    "weightedAverageShsOutDil": 10,
                    "epsDiluted": 1,
                },
            },
            "finnhub": {
                "2025-03-31": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 10,
                    "epsDiluted": 2,
                },
                "2025-06-30": {
                    "revenue": 110,
                    "weightedAverageShsOutDil": 10,
                    "epsDiluted": 1,
                },
            },
        }

        with (
            patch.object(
                valuation,
                "ENABLED_US_INCOME_STATEMENT_SOURCES",
                selected_sources("fmp", "finnhub"),
            ),
            patch.object(valuation, "add_sec_reference_values", new=AsyncMock()),
            patch.object(valuation.logger, "warning") as warning,
        ):
            resolved = asyncio.run(
                valuation.resolve_us_income_statement_quarters(
                    "MSFT", source_rows, periods=2
                )
            )

        assert [quarter["epsDiluted"] for quarter in resolved["eps"].values()] == [
            None,
            1,
        ]
        assert [quarter["revenue"] for quarter in resolved["rps"].values()] == [
            100,
            110,
        ]
        rendered_logs = [
            call.args[0].format(*call.args[1:]) for call in warning.call_args_list
        ]
        failure_log = next(log for log in rendered_logs if "field=epsDiluted" in log)
        assert "MSFT quarter 2025-03-31" in failure_log
        assert "FMP      date=2025-03-31 value=1" in failure_log
        assert "Finnhub  date=2025-03-31 value=2" in failure_log
        assert "SEC      date=2025-03-31 value=missing" in failure_log

    def test_diluted_share_consensus_failure_keeps_eps(self):
        source_rows = {
            "fmp": {
                "2025-03-31": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 10,
                    "epsDiluted": 1,
                }
            },
            "finnhub": {
                "2025-03-31": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 20,
                    "epsDiluted": 1,
                }
            },
        }

        with (
            patch.object(
                valuation,
                "ENABLED_US_INCOME_STATEMENT_SOURCES",
                selected_sources("fmp", "finnhub"),
            ),
            patch.object(valuation, "add_sec_reference_values", new=AsyncMock()),
            patch.object(valuation.logger, "warning") as warning,
        ):
            resolved = asyncio.run(
                valuation.resolve_us_income_statement_quarters(
                    "AAPL", source_rows, periods=1
                )
            )

        assert resolved == {
            "eps": {"2025-03-31": {"epsDiluted": 1}},
        }

        rendered_logs = [
            call.args[0].format(*call.args[1:]) for call in warning.call_args_list
        ]
        failure_log = next(log for log in rendered_logs if "Dropping latest" in log)
        assert "weightedAverageShsOutDil" in failure_log
        assert "AAPL quarter 2025-03-31" in failure_log
        assert any(
            "Skipping rps for AAPL: need 1 aligned quarters, found 0" in log
            for log in rendered_logs
        )
        assert not any("No consensus" in log for log in rendered_logs)

    def test_select_latest_required_quarters_reports_symbol_and_available_dates(self):
        with pytest.raises(
            ValueError,
            match=r"need 5 aligned quarters, found 2 for SPCX; "
            r"available=\['2025-03-31', '2026-03-31'\]",
        ):
            valuation.select_latest_required_quarters(
                {
                    "2026-03-31": {},
                    "2025-03-31": {},
                },
                5,
                symbol="SPCX",
                quarter_label="aligned quarters",
            )

    def test_format_sec_cik_normalizes_values(self):
        assert valuation.format_sec_cik("320193") == "0000320193"
        assert valuation.format_sec_cik(320193.0) == "0000320193"
        assert valuation.format_sec_cik("CIK 0000320193") == "0000320193"
        assert valuation.format_sec_cik(None) is None
        assert valuation.format_sec_cik("not-a-cik") is None

    def test_normalize_fiscal_quarter(self):
        for expected, values in {
            "Q1": (1, 1.0, "1", "Q1", "q1"),
            "Q2": (2, 2.0, "2", "Q2", "q2"),
            "Q3": (3, 3.0, "3", "Q3", "q3"),
            "Q4": (4, 4.0, "4", "Q4", "q4"),
        }.items():
            for value in values:
                assert valuation.normalize_fiscal_quarter(value) == expected

        for value in (0, 2.9, 5, "FY", None):
            assert valuation.normalize_fiscal_quarter(value) is None

    def test_normalize_source_row_scales_base_fields_only(self):
        row = valuation.normalize_source_row(
            {"revenue": 2, "shares": 3, "eps": 1.5},
            {
                "revenue": "revenue",
                "weightedAverageShsOutDil": "shares",
                valuation.EPS_XPS_FIELD: "eps",
            },
            base_field_scale=1_000_000,
        )

        assert row == {
            "revenue": 2000000,
            "weightedAverageShsOutDil": 3000000,
            "epsDiluted": 1.5,
        }

    def test_sanitize_source_field_value_rejects_non_positive_base_fields(self):
        for field in valuation.BASE_XPS_FIELDS:
            for value in (0, -1):
                assert valuation.sanitize_source_field_value(field, value) is None

        assert valuation.sanitize_source_field_value(valuation.EPS_XPS_FIELD, -1) == -1

    def test_dedupe_sec_rows_prefers_latest_amendment_per_period(self):
        rows = [
            {
                "form": "10-Q",
                "filed": "2025-04-20",
                "val": 10,
                "start": "2025-01-01",
                "end": "2025-03-31",
            },
            {
                "form": "10-Q/A",
                "filed": "2025-05-01",
                "val": 11,
                "start": "2025-01-01",
                "end": "2025-03-31",
            },
            {
                "form": "10-Q/A",
                "filed": "2025-05-02",
                "val": 13,
                "start": "2025-01-01",
                "end": "2025-03-31",
            },
            {
                "form": "10-Q",
                "filed": "2025-05-03",
                "val": 12,
                "start": "2025-01-01",
                "end": "2025-03-31",
            },
        ]

        df = valuation.dedupe_sec_rows(rows)

        assert df.to_dict("records") == [
            {
                "filed": pd.Timestamp("2025-05-02"),
                "val": 13,
                "start": pd.Timestamp("2025-01-01"),
                "end": pd.Timestamp("2025-03-31"),
            }
        ]

    def test_dedupe_sec_rows_applies_policy_independently_per_period(self):
        rows = [
            {
                "form": "10-Q",
                "filed": "2025-04-20",
                "val": 10,
                "start": "2025-01-01",
                "end": "2025-03-31",
            },
            {
                "form": "10-Q/A",
                "filed": "2025-05-02",
                "val": 13,
                "start": "2025-01-01",
                "end": "2025-03-31",
            },
            {
                "form": "10-Q",
                "filed": "2025-07-20",
                "val": 20,
                "start": "2025-04-01",
                "end": "2025-06-30",
            },
            {
                "form": "10-Q",
                "filed": "2025-08-01",
                "val": 22,
                "start": "2025-04-01",
                "end": "2025-06-30",
            },
        ]

        df = valuation.dedupe_sec_rows(rows)

        assert df.sort_values(["start", "end"]).to_dict("records") == [
            {
                "filed": pd.Timestamp("2025-05-02"),
                "val": 13,
                "start": pd.Timestamp("2025-01-01"),
                "end": pd.Timestamp("2025-03-31"),
            },
            {
                "filed": pd.Timestamp("2025-07-20"),
                "val": 20,
                "start": pd.Timestamp("2025-04-01"),
                "end": pd.Timestamp("2025-06-30"),
            },
        ]

    def test_dedupe_sec_rows_keeps_first_original_filing_per_period(self):
        rows = [
            {
                "form": "10-Q",
                "filed": "2025-04-20",
                "val": 10,
                "start": "2025-01-01",
                "end": "2025-03-31",
            },
            {
                "form": "10-Q",
                "filed": "2025-05-03",
                "val": 12,
                "start": "2025-01-01",
                "end": "2025-03-31",
            },
        ]

        df = valuation.dedupe_sec_rows(rows)

        assert df.iloc[0]["val"] == 10

    def test_dedupe_sec_rows_returns_expected_empty_shape(self):
        assert (
            valuation.dedupe_sec_rows([{"form": "8-K"}]).columns.tolist()
            == valuation.SEC_DEDUPE_COLS
        )
        assert valuation.dedupe_sec_rows([{"form": "8-K"}]).empty

    def test_dedupe_sec_rows_keeps_expected_empty_shape_after_dropping_rows(self):
        df = valuation.dedupe_sec_rows(
            [
                {
                    "form": "10-Q",
                    "filed": "2025-04-20",
                    "val": 10,
                    "start": None,
                    "end": "2025-03-31",
                }
            ]
        )

        assert df.columns.tolist() == valuation.SEC_DEDUPE_COLS
        assert df.empty

    def test_dedupe_sec_rows_drops_invalid_dates(self):
        valid_row = {
            "form": "10-Q",
            "filed": "2025-04-20",
            "val": 10,
            "start": "2025-01-01",
            "end": "2025-03-31",
        }

        for column in ("filed", "start", "end"):
            df = valuation.dedupe_sec_rows([{**valid_row, column: "not a date"}])

            assert df.empty

    def test_select_sec_fact_requires_exactly_one_date_window_match(self):
        rows = sec_frame(
            [
                {
                    "filed": "2025-04-20",
                    "val": 10,
                    "start": "2025-01-01",
                    "end": "2025-03-31",
                }
            ]
        )

        match = valuation.select_sec_fact(
            rows,
            "single match",
            pd.Timestamp("2025-01-01"),
            pd.Timestamp("2025-03-31"),
        )

        assert match["val"] == 10
        assert (
            valuation.select_sec_fact(
                sec_frame(
                    [
                        {
                            "filed": "2025-04-20",
                            "val": 10,
                            "start": "2024-12-01",
                            "end": "2025-03-31",
                        }
                    ]
                ),
                "strict boundary",
                pd.Timestamp("2025-01-01"),
                pd.Timestamp("2025-03-31"),
                log_errors=False,
            )
            is None
        )

    def test_select_sec_fact_rejects_ambiguous_matches(self):
        rows = sec_frame(
            [
                {
                    "filed": "2025-04-20",
                    "val": 10,
                    "start": "2025-01-01",
                    "end": "2025-03-31",
                },
                {
                    "filed": "2025-04-21",
                    "val": 11,
                    "start": "2025-01-15",
                    "end": "2025-03-31",
                },
            ]
        )

        assert (
            valuation.select_sec_fact(
                rows,
                "ambiguous",
                pd.Timestamp("2025-01-01"),
                pd.Timestamp("2025-03-31"),
                log_errors=False,
            )
            is None
        )

    def test_derive_sec_q4_value_uses_annual_less_q1_to_q3(self):
        rows = sec_frame(
            [
                {
                    "filed": "2026-02-01",
                    "val": 100,
                    "start": "2025-01-01",
                    "end": "2025-12-31",
                },
                {
                    "filed": "2025-11-01",
                    "val": 60,
                    "start": "2025-01-01",
                    "end": "2025-09-30",
                },
            ]
        )

        assert (
            valuation.derive_sec_q4_value(
                "flow", rows, "q4 EPS", pd.Timestamp("2025-12-31")
            )
            == 40
        )

    def test_lookup_sec_field_value_uses_strict_quarter_window(self):
        fact = {
            "filed": "2025-04-20",
            "val": 10,
            "start": "2025-01-01",
            "end": "2025-03-31",
        }
        cases = (
            ("start just above minimum", "start", "2024-12-01", 10),
            ("start at minimum", "start", "2024-11-30", None),
            ("start just below maximum", "start", "2025-01-30", 10),
            ("start at maximum", "start", "2025-01-31", None),
            ("end just above minimum", "end", "2025-03-01", 10),
            ("end at minimum", "end", "2025-02-28", None),
            ("end just below maximum", "end", "2025-04-29", 10),
            ("end at maximum", "end", "2025-04-30", None),
        )
        metadata = valuation.SecQuarterMetadata("2025-03-31", "Q1")

        for _label, key, value, expected in cases:
            assert (
                valuation.lookup_sec_field_value(
                    "revenue",
                    "0000320193",
                    metadata,
                    sec_frame([{**fact, key: value}]),
                    q4_value_kind="flow",
                )
                == expected
            )

    def test_derive_sec_q4_value_uses_strict_annual_and_q1_to_q3_windows(self):
        annual_fact = {
            "filed": "2026-02-01",
            "val": 100,
            "start": "2025-01-01",
            "end": "2025-12-31",
        }
        q1_to_q3_fact = {
            "filed": "2025-11-01",
            "val": 60,
            "start": "2025-01-01",
            "end": "2025-09-30",
        }
        cases = (
            ("annual start just above minimum", {"start": "2024-12-01"}, True, {}, 40),
            ("annual start at minimum", {"start": "2024-11-30"}, False, {}, None),
            ("annual start just below maximum", {"start": "2025-01-30"}, True, {}, 40),
            ("annual start at maximum", {"start": "2025-01-31"}, False, {}, None),
            ("annual end just above minimum", {"end": "2025-12-01"}, False, {}, 40),
            ("annual end at minimum", {"end": "2025-11-30"}, False, {}, None),
            ("annual end just below maximum", {"end": "2026-01-30"}, False, {}, 40),
            ("annual end at maximum", {"end": "2026-01-31"}, False, {}, None),
            ("Q1-Q3 start just above minimum", {}, False, {"start": "2024-12-02"}, 40),
            ("Q1-Q3 start at minimum", {}, False, {"start": "2024-12-01"}, None),
            ("Q1-Q3 start just below maximum", {}, False, {"start": "2025-01-31"}, 40),
            ("Q1-Q3 start at maximum", {}, False, {"start": "2025-02-01"}, None),
            ("Q1-Q3 end just above minimum", {}, False, {"end": "2025-09-02"}, 40),
            ("Q1-Q3 end at minimum", {}, False, {"end": "2025-09-01"}, None),
            ("Q1-Q3 end just below maximum", {}, False, {"end": "2025-10-31"}, 40),
            ("Q1-Q3 end at maximum", {}, False, {"end": "2025-11-01"}, None),
        )

        for _label, annual_updates, align_q1_to_q3, q1_to_q3_updates, expected in cases:
            annual = {**annual_fact, **annual_updates}
            q1_to_q3 = q1_to_q3_fact.copy()
            if align_q1_to_q3:
                q1_to_q3.update(
                    start=annual["start"],
                    end=(
                        pd.Timestamp(annual["start"]) + pd.DateOffset(months=9)
                    ).strftime("%Y-%m-%d"),
                )
            q1_to_q3.update(q1_to_q3_updates)

            assert (
                valuation.derive_sec_q4_value(
                    "flow",
                    sec_frame([annual, q1_to_q3]),
                    "q4 revenue",
                    pd.Timestamp("2025-12-31"),
                    log_errors=False,
                )
                == expected
            )

    def test_derive_sec_q4_value_handles_average_share_count(self):
        rows = sec_frame(
            [
                {
                    "filed": "2026-02-01",
                    "val": 25,
                    "start": "2025-01-01",
                    "end": "2025-12-31",
                },
                {
                    "filed": "2025-11-01",
                    "val": 20,
                    "start": "2025-01-01",
                    "end": "2025-09-30",
                },
            ]
        )

        assert (
            valuation.derive_sec_q4_value(
                "average", rows, "q4 shares", pd.Timestamp("2025-12-31")
            )
            == 40
        )

    def test_lookup_sec_field_value_prefers_exact_q4_fact_over_derived_value(self):
        rows = sec_frame(
            [
                {
                    "filed": "2026-01-20",
                    "val": 25,
                    "start": "2025-10-01",
                    "end": "2025-12-31",
                },
                {
                    "filed": "2026-02-01",
                    "val": 100,
                    "start": "2025-01-01",
                    "end": "2025-12-31",
                },
                {
                    "filed": "2025-11-01",
                    "val": 60,
                    "start": "2025-01-01",
                    "end": "2025-09-30",
                },
            ]
        )
        metadata = valuation.SecQuarterMetadata("2025-12-31", "Q4")

        assert (
            valuation.lookup_sec_field_value(
                "revenue", "0000320193", metadata, rows, q4_value_kind="flow"
            )
            == 25
        )

    def test_lookup_sec_field_value_derives_q4_when_exact_fact_missing(self):
        rows = sec_frame(
            [
                {
                    "filed": "2026-02-01",
                    "val": 100,
                    "start": "2025-01-01",
                    "end": "2025-12-31",
                },
                {
                    "filed": "2025-11-01",
                    "val": 60,
                    "start": "2025-01-01",
                    "end": "2025-09-30",
                },
            ]
        )
        metadata = valuation.SecQuarterMetadata("2025-12-31", "Q4")

        assert (
            valuation.lookup_sec_field_value(
                "revenue", "0000320193", metadata, rows, q4_value_kind="flow"
            )
            == 40
        )

    def test_select_sec_cik_prefers_fmp_and_falls_back_to_massive(self):
        fmp_rows = {"2025-03-31": {"cik": "320193"}}
        massive_rows = {"2025-03-31": {"cik": "789019"}}
        with patch.object(
            valuation,
            "ENABLED_US_INCOME_STATEMENT_SOURCES",
            selected_sources("fmp", "massive"),
        ):
            assert (
                valuation.select_sec_cik(
                    valuation.build_aligned_source_quarters(
                        {"fmp": fmp_rows, "massive": massive_rows}
                    )
                )
                == "0000320193"
            )
            assert (
                valuation.select_sec_cik(
                    valuation.build_aligned_source_quarters(
                        {"fmp": {"2025-03-31": {}}, "massive": massive_rows}
                    )
                )
                == "0000789019"
            )
            assert (
                valuation.select_sec_cik(
                    valuation.build_aligned_source_quarters(
                        {"fmp": {"2025-03-31": {}}, "massive": {"2025-03-31": {}}}
                    )
                )
                is None
            )

    def test_alignment_retains_provider_date_for_sec_metadata(self):
        source_rows = {
            "finnhub": {"2025-06-30": {"revenue": 100}},
            "fmp": {
                "2025-06-29": {
                    "revenue": 100,
                    "cik": "320193",
                    "quarter": "Q2",
                }
            },
        }

        with patch.object(
            valuation,
            "ENABLED_US_INCOME_STATEMENT_SOURCES",
            selected_sources("finnhub", "fmp"),
        ):
            aligned_quarters = valuation.build_aligned_source_quarters(source_rows)

        assert list(aligned_quarters) == ["2025-06-30"]
        assert valuation.build_sec_quarter_metadata(aligned_quarters) == {
            "2025-06-30": valuation.SecQuarterMetadata("2025-06-29", "Q2")
        }

    def test_sec_cik_uses_later_source_row_while_metadata_uses_first(self):
        source_rows = {
            "fmp": {
                "2025-03-31": {"quarter": "Q1"},
                "2025-04-05": {"cik": "320193", "quarter": "Q1"},
            }
        }
        aligned_quarters = valuation.build_aligned_source_quarters(source_rows)

        assert valuation.select_sec_cik(aligned_quarters) == "0000320193"
        assert valuation.build_sec_quarter_metadata(aligned_quarters) == {
            "2025-03-31": valuation.SecQuarterMetadata("2025-03-31", "Q1")
        }

    def test_build_sec_quarter_metadata_uses_fmp_then_massive_priority(self):
        aligned_quarters = {
            "2025-03-31": valuation.AlignedQuarter(),
            "2025-06-30": valuation.AlignedQuarter(),
            "2025-09-30": valuation.AlignedQuarter(),
        }
        aligned_quarters["2025-03-31"].source_periods["fmp"] = [
            valuation.SourcePeriod("2025-03-31", {"quarter": "Q1"}),
        ]
        aligned_quarters["2025-06-30"].source_periods.update(
            {
                "fmp": [valuation.SourcePeriod("2025-06-29", {"quarter": "Q2"})],
                "massive": [valuation.SourcePeriod("2025-06-30", {"quarter": 3})],
            }
        )
        aligned_quarters["2025-09-30"].source_periods["massive"] = [
            valuation.SourcePeriod("2025-09-30", {"quarter": 3}),
        ]

        metadata = valuation.build_sec_quarter_metadata(aligned_quarters)

        assert metadata == {
            "2025-03-31": valuation.SecQuarterMetadata("2025-03-31", "Q1"),
            "2025-06-30": valuation.SecQuarterMetadata("2025-06-29", "Q2"),
            "2025-09-30": valuation.SecQuarterMetadata("2025-09-30", "Q3"),
        }


class TestFetchSecConceptRows:
    async def test_fetch_sec_concept_rows_fetches_and_dedupes_requested_unit(self):
        response = """
        {
          "units": {
            "USD": [
              {
                "form": "10-Q",
                "filed": "2025-04-20",
                "val": 10,
                "start": "2025-01-01",
                "end": "2025-03-31"
              },
              {
                "form": "10-Q/A",
                "filed": "2025-05-01",
                "val": 11,
                "start": "2025-01-01",
                "end": "2025-03-31"
              }
            ]
          }
        }
        """
        cached_get = AsyncMock(return_value=response)

        with patch.object(valuation.shared, "cached_get", cached_get):
            rows = await valuation.fetch_sec_concept_rows(
                "0000320193", "Revenues", "USD"
            )

        cached_get.assert_awaited_once_with(
            valuation.SEC_COMPANY_CONCEPT_URL.format("0000320193", "Revenues"),
            headers={"User-Agent": valuation.SEC_USER_AGENT},
        )
        assert rows.to_dict("records") == [
            {
                "filed": pd.Timestamp("2025-05-01"),
                "val": 11,
                "start": pd.Timestamp("2025-01-01"),
                "end": pd.Timestamp("2025-03-31"),
            }
        ]

    async def test_first_available_field_skips_concept_processing_failures(self):
        with patch.object(
            valuation,
            "fetch_sec_concept_rows",
            side_effect=RuntimeError("bad SEC response"),
        ):
            result = await valuation.fetch_first_available_sec_field(
                "0000320193", "weightedAverageShsOutDil"
            )

        assert result is None


class TestFetchSecValuesForQuarters:
    async def test_fetches_required_repair_fields_and_returns_only_usable_values(self):
        metadata_by_quarter = {
            "2025-03-31": valuation.SecQuarterMetadata("2025-03-31", "Q1"),
            "2025-06-30": valuation.SecQuarterMetadata("2025-06-30", "Q2"),
        }
        frames_by_concept = {
            "RevenueFromContractWithCustomerExcludingAssessedTax": sec_frame([{}]),
            "Revenues": sec_frame([{}]),
            "WeightedAverageNumberOfDilutedSharesOutstanding": sec_frame([{}]),
            "EarningsPerShareDiluted": sec_frame([{}]),
        }
        values_by_field_concept_and_date = {
            (
                "revenue",
                "RevenueFromContractWithCustomerExcludingAssessedTax",
                "2025-03-31",
            ): 101,
            (
                "revenue",
                "RevenueFromContractWithCustomerExcludingAssessedTax",
                "2025-06-30",
            ): 0,
            (
                "weightedAverageShsOutDil",
                "WeightedAverageNumberOfDilutedSharesOutstanding",
                "2025-03-31",
            ): 12,
            (
                "weightedAverageShsOutDil",
                "WeightedAverageNumberOfDilutedSharesOutstanding",
                "2025-06-30",
            ): 0,
            ("epsDiluted", "EarningsPerShareDiluted", "2025-03-31"): 1.2,
            ("epsDiluted", "EarningsPerShareDiluted", "2025-06-30"): float("nan"),
        }
        fetched_fields = []
        q4_value_kinds = []

        async def fake_fetch_sec_concept_rows(cik, concept, unit):
            assert cik == "0000320193"
            fetched_fields.append(concept)
            return frames_by_concept[concept]

        def fake_lookup_sec_field_value(
            field, cik, metadata, sec_rows, *, q4_value_kind
        ):
            concept = next(
                concept
                for concept, frame in frames_by_concept.items()
                if frame is sec_rows
            )
            q4_value_kinds.append((field, concept, q4_value_kind))
            return values_by_field_concept_and_date[(field, concept, metadata.date)]

        with (
            patch.object(
                valuation,
                "fetch_sec_concept_rows",
                side_effect=fake_fetch_sec_concept_rows,
            ),
            patch.object(
                valuation,
                "lookup_sec_field_value",
                side_effect=fake_lookup_sec_field_value,
            ),
        ):
            values = await valuation.fetch_sec_values_for_quarters(
                "0000320193",
                metadata_by_quarter,
                [
                    "revenue",
                    "epsDiluted",
                    "weightedAverageShsOutDil",
                    "revenue",
                ],
            )

        assert fetched_fields == [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "EarningsPerShareDiluted",
            "WeightedAverageNumberOfDilutedSharesOutstanding",
        ]
        assert q4_value_kinds == [
            ("revenue", "RevenueFromContractWithCustomerExcludingAssessedTax", "flow"),
            ("revenue", "RevenueFromContractWithCustomerExcludingAssessedTax", "flow"),
            ("epsDiluted", "EarningsPerShareDiluted", "flow"),
            ("epsDiluted", "EarningsPerShareDiluted", "flow"),
            (
                "weightedAverageShsOutDil",
                "WeightedAverageNumberOfDilutedSharesOutstanding",
                "average",
            ),
            (
                "weightedAverageShsOutDil",
                "WeightedAverageNumberOfDilutedSharesOutstanding",
                "average",
            ),
        ]
        assert values == {
            "2025-03-31": {
                "revenue": 101,
                "weightedAverageShsOutDil": 12,
                "epsDiluted": 1.2,
            }
        }

    async def test_skips_an_empty_field_frame(self):
        metadata_by_quarter = {
            "2025-03-31": valuation.SecQuarterMetadata("2025-03-31", "Q1"),
        }

        with (
            patch.object(
                valuation,
                "fetch_sec_concept_rows",
                return_value=sec_frame([]),
            ),
            patch.object(
                valuation,
                "lookup_sec_field_value",
                side_effect=AssertionError("SEC lookup should not run"),
            ),
        ):
            values = await valuation.fetch_sec_values_for_quarters(
                "0000320193",
                metadata_by_quarter,
                ["weightedAverageShsOutDil"],
            )

        assert values == {}

    async def test_keeps_revenue_from_the_available_sec_concept(self):
        metadata_by_quarter = {
            "2025-03-31": valuation.SecQuarterMetadata("2025-03-31", "Q1"),
        }
        fetched_sources = []

        async def fake_fetch_sec_concept_rows(cik, concept, unit):
            assert cik == "0000320193"
            fetched_sources.append(concept)
            return (
                sec_frame([])
                if concept == "RevenueFromContractWithCustomerExcludingAssessedTax"
                else sec_frame([{}])
            )

        with (
            patch.object(
                valuation,
                "fetch_sec_concept_rows",
                side_effect=fake_fetch_sec_concept_rows,
            ),
            patch.object(valuation, "lookup_sec_field_value", return_value=101),
        ):
            values = await valuation.fetch_sec_values_for_quarters(
                "0000320193", metadata_by_quarter, ["revenue"]
            )

        assert fetched_sources == [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues",
        ]
        assert values == {"2025-03-31": {"revenue": 101}}

    async def test_falls_back_to_revenues_when_preferred_concept_fails(self):
        metadata_by_quarter = {
            "2025-03-31": valuation.SecQuarterMetadata("2025-03-31", "Q1"),
        }
        request = Request("GET", "https://data.sec.gov/api/xbrl/companyconcept")
        errors = (
            HTTPStatusError(
                "Not found", request=request, response=Response(404, request=request)
            ),
            HTTPStatusError(
                "Server error", request=request, response=Response(500, request=request)
            ),
            RuntimeError("bad SEC response"),
        )

        for error in errors:
            fetched_concepts = []

            async def fake_fetch_sec_concept_rows(
                cik,
                concept,
                unit,
                _fetched_concepts=fetched_concepts,
                _error=error,
            ):
                assert (cik, unit) == ("0000320193", "USD")
                _fetched_concepts.append(concept)
                if concept == "RevenueFromContractWithCustomerExcludingAssessedTax":
                    raise _error
                return sec_frame([{}])

            with (
                patch.object(
                    valuation,
                    "fetch_sec_concept_rows",
                    side_effect=fake_fetch_sec_concept_rows,
                ),
                patch.object(valuation, "lookup_sec_field_value", return_value=101),
            ):
                values = await valuation.fetch_sec_values_for_quarters(
                    "0000320193", metadata_by_quarter, ["revenue"]
                )

            assert fetched_concepts == [
                "RevenueFromContractWithCustomerExcludingAssessedTax",
                "Revenues",
            ]
            assert values == {"2025-03-31": {"revenue": 101}}

    async def test_continues_when_a_field_has_no_sec_data(self):
        metadata_by_quarter = {
            "2025-03-31": valuation.SecQuarterMetadata("2025-03-31", "Q1"),
        }

        async def fake_fetch_sec_concept_rows(cik, concept, unit):
            if concept == "WeightedAverageNumberOfDilutedSharesOutstanding":
                return sec_frame([])
            return sec_frame([{}])

        with (
            patch.object(
                valuation,
                "fetch_sec_concept_rows",
                side_effect=fake_fetch_sec_concept_rows,
            ),
            patch.object(valuation, "lookup_sec_field_value", return_value=1.2),
        ):
            values = await valuation.fetch_sec_values_for_quarters(
                "0000320193",
                metadata_by_quarter,
                ["weightedAverageShsOutDil", "epsDiluted"],
            )

        assert values == {"2025-03-31": {"epsDiluted": 1.2}}


class TestAddSecReferenceValues:
    async def test_add_sec_reference_values_adds_supported_repair_fields(self):
        source_rows = {
            "fmp": {
                "2025-03-31": {
                    "revenue": 100,
                    "weightedAverageShsOutDil": 10,
                    "cik": "320193",
                    "quarter": "Q1",
                }
            }
        }
        aligned_quarters = valuation.build_aligned_source_quarters(source_rows)
        frames_by_concept = {
            "RevenueFromContractWithCustomerExcludingAssessedTax": sec_frame(
                [
                    {
                        "filed": "2025-04-20",
                        "val": 101,
                        "start": "2025-01-01",
                        "end": "2025-03-31",
                    }
                ]
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": sec_frame(
                [
                    {
                        "filed": "2025-04-20",
                        "val": 12,
                        "start": "2025-01-01",
                        "end": "2025-03-31",
                    }
                ]
            ),
        }

        fetched_fields = []

        async def fake_fetch_sec_concept_rows(cik, concept, unit):
            assert cik == "0000320193"
            fetched_fields.append(concept)
            return frames_by_concept[concept]

        with patch.object(
            valuation,
            "fetch_sec_concept_rows",
            side_effect=fake_fetch_sec_concept_rows,
        ):
            await valuation.add_sec_reference_values(
                "AAPL",
                aligned_quarters,
                ["revenue", "weightedAverageShsOutDil", "revenue"],
            )

        assert fetched_fields == [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "WeightedAverageNumberOfDilutedSharesOutstanding",
        ]
        assert aligned_quarters["2025-03-31"].fields["revenue"] == {
            "fmp": 100,
            "sec": 101,
        }
        assert (
            aligned_quarters["2025-03-31"].fields["weightedAverageShsOutDil"]["sec"]
            == 12
        )

    async def test_add_sec_reference_values_skips_without_cik_or_metadata(self):
        without_cik = valuation.build_aligned_source_quarters(
            {"fmp": {"2025-03-31": {"revenue": 100}}}
        )
        without_metadata = valuation.build_aligned_source_quarters(
            {"fmp": {"2025-03-31": {"revenue": 100, "cik": "320193"}}}
        )

        async def fail_if_called(cik, concept, unit):
            raise AssertionError("SEC fetch should not run")

        with patch.object(
            valuation, "fetch_sec_concept_rows", side_effect=fail_if_called
        ):
            await valuation.add_sec_reference_values("AAPL", without_cik, ["revenue"])
            await valuation.add_sec_reference_values(
                "AAPL",
                without_metadata,
                ["revenue"],
            )

        assert without_cik["2025-03-31"].fields == {"revenue": {"fmp": 100}}
        assert without_metadata["2025-03-31"].fields == {"revenue": {"fmp": 100}}
