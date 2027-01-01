"""Phase 13.4 unit & adversarial tests for RBI WSS rates, holidays, CAs & windowed coverage."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from market_data.foundation import (
    FormatSupportStatus,
    FoundationDatasetKind,
    FoundationIngestionPipeline,
    FoundationValidationError,
    HistoricalFoundationRepository,
    IncompleteManifestError,
    RawArchiveIntegrityError,
    ReferenceRateBenchmark,
    SourceFormatKind,
    SourceManifest,
    UnverifiedSourceFormatError,
    WindowedCoverageAssessment,
    assess_dataset_quality,
    build_nse_phase134_calendar,
    build_phase134_blocked_sources,
    compute_bytes_sha256,
    compute_foundation_sha256,
    list_source_format_support,
    parse_nse_corporate_actions_adapter,
    parse_nse_holiday_master_adapter,
    parse_raw_rbi_fbil_rates_csv,
    parse_rbi_wss_rates_adapter,
)
from market_data.historical.enums import (
    ConflictPolicy,
    CorporateActionType,
    DataOrigin,
)


def _make_manifest(
    *,
    manifest_id: str,
    kind: FoundationDatasetKind,
    fmt: SourceFormatKind,
    raw: bytes,
    rel_path: str,
    version: str = "unit-134-v1",
    avail: datetime | None = None,
    retrieved: datetime | None = None,
) -> SourceManifest:
    av = avail or datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
    rt = retrieved or datetime(2026, 12, 30, 1, 0, tzinfo=UTC)
    return SourceManifest(
        manifest_id=manifest_id,
        dataset_kind=kind,
        source_format=fmt,
        support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
        source_identifier="phase134_unit_src",
        dataset_version=version,
        raw_relative_path=rel_path,
        raw_sha256=compute_bytes_sha256(raw),
        byte_size=len(raw),
        retrieved_at_utc=rt,
        available_at_utc=av,
        data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
        circular_or_doc_reference="Phase 13.4 Unit Verification",
    )


def test_source_format_registry_and_raw_rbi_fbil_blocker() -> None:
    caps = {c.source_format: c for c in list_source_format_support()}
    for fmt in (
        SourceFormatKind.RBI_WSS_RATES_HTML,
        SourceFormatKind.NSE_HOLIDAY_MASTER_JSON,
        SourceFormatKind.NSE_CORPORATE_ACTIONS_JSON,
    ):
        assert caps[fmt].support_status == FormatSupportStatus.VERIFIED_SUPPORTED

    assert (
        caps[SourceFormatKind.RBI_FBIL_RATE_UNVERIFIED].support_status
        == FormatSupportStatus.BLOCKED_MISSING_OFFICIAL_SAMPLE
    )
    with pytest.raises(UnverifiedSourceFormatError):
        parse_raw_rbi_fbil_rates_csv("any_unverified_rate.csv")

    blocked = build_phase134_blocked_sources()
    assert len(blocked) == 3
    assert any("MIBOR" in b.source_name and "RECAPTCHA" in b.blocker_category for b in blocked)


def test_rbi_wss_html_adapter_handles_inline_headers_full_month_sentinels_and_errors() -> None:
    # Inline Item/Week Ended across Dec->Jan rollover + June full month + '..' sentinel cell
    html_inline = b"""
    <html><body>
    <table>
      <tr><td>Date : Jan 23, 2026</td></tr>
      <tr><td>Item/Week Ended</td><td>Jan. 17</td><td>Dec. 19</td><td>Dec. 26</td>
          <td>Jan. 02</td><td>Jan. 09</td><td>June 16</td></tr>
      <tr><td>Call Money Rate (Weighted Average)</td><td>6.50</td><td>5.37</td><td>5.40</td>
          <td>5.41</td><td>5.45</td><td>5.50</td></tr>
      <tr><td>91-Day Treasury Bill (Primary) Yield</td><td>6.47</td><td>5.28</td><td>..</td>
          <td>5.30</td><td>5.35</td><td>5.40</td></tr>
      <tr><td>182-Day Treasury Bill (Primary) Yield</td><td>6.60</td><td>5.50</td><td>5.51</td>
          <td>..</td><td>5.55</td><td>5.60</td></tr>
      <tr><td>364-Day Treasury Bill (Primary) Yield</td><td>6.63</td><td>5.50</td><td>5.52</td>
          <td>5.53</td><td>5.54</td><td>-</td></tr>
    </table>
    </body></html>
    """
    man = _make_manifest(
        manifest_id="man_rbi_u1",
        kind=FoundationDatasetKind.RISK_FREE_RATE,
        fmt=SourceFormatKind.RBI_WSS_RATES_HTML,
        raw=html_inline,
        rel_path="rbi_inline.html",
        version="rbi-u1-v1",
        avail=datetime(2026, 1, 23, 12, 0, tzinfo=UTC),
    )
    rows = parse_rbi_wss_rates_adapter(html_inline.decode("utf-8"), manifest=man, is_raw_html=True)
    # 6 Call + 5 91D + 5 182D + 5 364D = 21 ('..' and '-' skipped honestly, never zero-filled)
    assert len(rows) == 21
    by_key = {(r.benchmark, r.observation_date): r for r in rows}
    assert (ReferenceRateBenchmark.RBI_91D_TBILL, date(2025, 12, 26)) not in by_key
    assert by_key[(ReferenceRateBenchmark.RBI_91D_TBILL, date(2025, 12, 19))].rate_annualized == (
        Decimal("0.0528")
    )
    assert by_key[
        (ReferenceRateBenchmark.RBI_CALL_MONEY_WAR, date(2025, 1, 17))
    ].rate_annualized == Decimal("0.0650")

    # Wrong format & corrupted numeric rate must fail closed
    wrong_man = _make_manifest(
        manifest_id="man_rbi_badfmt",
        kind=FoundationDatasetKind.RISK_FREE_RATE,
        fmt=SourceFormatKind.NSE_CIRCULAR_PDF,
        raw=html_inline,
        rel_path="rbi_inline.html",
    )
    with pytest.raises(UnverifiedSourceFormatError):
        parse_rbi_wss_rates_adapter(
            html_inline.decode("utf-8"), manifest=wrong_man, is_raw_html=True
        )

    bad_num = html_inline.decode("utf-8").replace("5.28", "INVALID_PCT")
    with pytest.raises(FoundationValidationError, match="Non-numeric RBI WSS yield"):
        parse_rbi_wss_rates_adapter(bad_num, manifest=man, is_raw_html=True)

    no_date = "<html><body><table><tr><td>Call Money Rate</td></tr></table></body></html>"
    with pytest.raises(FoundationValidationError, match="missing publication Date"):
        parse_rbi_wss_rates_adapter(no_date, manifest=man, is_raw_html=True)


def test_rbi_wss_batch_causality_revisions_and_parquet_tamper(tmp_path: Path) -> None:
    repo = HistoricalFoundationRepository(tmp_path / "rbi_store")
    pipe = FoundationIngestionPipeline(repo, conflict_policy=ConflictPolicy.QUARANTINE_AND_SKIP)

    w1_html = b"""
    <html><body><table>
      <tr><td>Date : Dec 18, 2026</td></tr>
      <tr><td>Item/Week Ended</td><td>2025</td><td colspan="5">2026</td></tr>
      <tr><td>Dec. 12</td><td>Nov. 13</td><td>Nov. 20</td><td>Nov. 27</td>
          <td>Dec. 4</td><td>Dec. 11</td></tr>
      <tr><td>Call Money Rate (Weighted Average)</td><td>5.30</td><td>5.60</td><td>5.70</td>
          <td>5.75</td><td>5.80</td><td>5.93</td></tr>
      <tr><td>91-Day Treasury Bill (Primary) Yield</td><td>5.25</td><td>5.85</td><td>5.86</td>
          <td>5.88</td><td>6.11</td><td>6.14</td></tr>
      <tr><td>182-Day Treasury Bill (Primary) Yield</td><td>5.50</td><td>6.50</td><td>6.51</td>
          <td>6.53</td><td>6.64</td><td>6.65</td></tr>
      <tr><td>364-Day Treasury Bill (Primary) Yield</td><td>5.50</td><td>6.60</td><td>6.62</td>
          <td>6.64</td><td>6.75</td><td>6.75</td></tr>
    </table></body></html>
    """
    # Week 2 bulletin revises Dec 11 91-Day T-Bill from 6.14 -> 6.15 and adds Dec 18 = 6.13
    w2_html = b"""
    <html><body><table>
      <tr><td>Date : Dec 25, 2026</td></tr>
      <tr><td>Item/Week Ended</td><td>2025</td><td colspan="5">2026</td></tr>
      <tr><td>Dec. 19</td><td>Nov. 20</td><td>Nov. 27</td><td>Dec. 4</td>
          <td>Dec. 11</td><td>Dec. 18</td></tr>
      <tr><td>Call Money Rate (Weighted Average)</td><td>5.37</td><td>5.70</td><td>5.75</td>
          <td>5.80</td><td>5.93</td><td>6.01</td></tr>
      <tr><td>91-Day Treasury Bill (Primary) Yield</td><td>5.28</td><td>5.86</td><td>5.88</td>
          <td>6.11</td><td>6.15</td><td>6.13</td></tr>
      <tr><td>182-Day Treasury Bill (Primary) Yield</td><td>5.50</td><td>6.51</td><td>6.53</td>
          <td>6.64</td><td>6.65</td><td>6.64</td></tr>
      <tr><td>364-Day Treasury Bill (Primary) Yield</td><td>5.50</td><td>6.62</td><td>6.64</td>
          <td>6.75</td><td>6.75</td><td>6.73</td></tr>
    </table></body></html>
    """

    p1 = tmp_path / "wss_20261218.html"
    p2 = tmp_path / "wss_20261225.html"
    p1.write_bytes(w1_html)
    p2.write_bytes(w2_html)

    m1 = _make_manifest(
        manifest_id="man_w1",
        kind=FoundationDatasetKind.RISK_FREE_RATE,
        fmt=SourceFormatKind.RBI_WSS_RATES_HTML,
        raw=w1_html,
        rel_path="wss_20261218.html",
        version="rbi-wss-20261218-v1",
        avail=datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
    )
    m2 = _make_manifest(
        manifest_id="man_w2",
        kind=FoundationDatasetKind.RISK_FREE_RATE,
        fmt=SourceFormatKind.RBI_WSS_RATES_HTML,
        raw=w2_html,
        rel_path="wss_20261225.html",
        version="rbi-wss-20261225-v1",
        avail=datetime(2026, 12, 25, 12, 0, tzinfo=UTC),
    )

    out, rates = pipe.ingest_rbi_wss_html_batch(
        [(p2, m2), (p1, m1)],  # intentionally reversed input order
        consolidated_dataset_version="rbi-wss-batch-v1",
        consolidated_manifest_id="man_rbi_batch_v1",
    )
    assert out.ingestion_record.is_idempotent_replay is False
    assert len(rates) == 33  # 8 unique dates x 4 benchmarks + 1 Dec 11 revision (6.14 -> 6.15)

    fstore = repo.foundation_store
    # Prior to Dec 25 release, Dec 18 rate is causally invisible; Nov 27 rate has Dec 18 avail
    dec18_asof = fstore.get_risk_free_rate_as_of(
        benchmark=ReferenceRateBenchmark.RBI_91D_TBILL,
        tenor_days=91,
        as_of_utc=datetime(2026, 12, 24, 15, 0, tzinfo=UTC),
    )
    assert dec18_asof is not None
    assert dec18_asof.observation_date == date(2026, 12, 11)
    assert dec18_asof.rate_annualized == Decimal("0.0614")

    dec25_asof = fstore.get_risk_free_rate_as_of(
        benchmark=ReferenceRateBenchmark.RBI_91D_TBILL,
        tenor_days=91,
        as_of_utc=datetime(2026, 12, 25, 13, 0, tzinfo=UTC),
    )
    assert dec25_asof is not None
    assert dec25_asof.observation_date == date(2026, 12, 18)
    assert dec25_asof.rate_annualized == Decimal("0.0613")

    # Never mislabel RBI Call Money WAR as FBIL MIBOR
    assert (
        fstore.get_risk_free_rate_as_of(
            benchmark=ReferenceRateBenchmark.FBIL_OVERNIGHT_MIBOR,
            tenor_days=1,
            as_of_utc=datetime(2026, 12, 29, 13, 0, tzinfo=UTC),
        )
        is None
    )

    # Idempotent replay works cleanly, while altered raw file fails IncompleteManifestError
    out_rep, _ = pipe.ingest_rbi_wss_html_batch(
        [(p1, m1), (p2, m2)],
        consolidated_dataset_version="rbi-wss-batch-v1",
        consolidated_manifest_id="man_rbi_batch_v1",
    )
    assert out_rep.ingestion_record.is_idempotent_replay is True
    assert out_rep.ingestion_record.persisted_count == 0

    p1.write_bytes(b"corrupted-html")
    with pytest.raises(RawArchiveIntegrityError):
        pipe.ingest_rbi_wss_html_batch(
            [(p1, m1), (p2, m2)],
            consolidated_dataset_version="rbi-wss-batch-v1",
            consolidated_manifest_id="man_rbi_batch_v1",
        )


def test_holiday_master_corporate_actions_and_window_fail_closed_gates() -> None:
    hm_json = json.dumps(
        {
            "FO": [
                {"tradingDate": "15-Jan-2026", "description": "Municipal Corporation Election"},
                {"tradingDate": "21-Mar-2026", "description": "Id-Ul-Fitr (Weekend)"},
                {"tradingDate": "08-Nov-2026", "description": "Diwali Laxmi Pujan*"},
            ]
        }
    ).encode("utf-8")
    hm_man = _make_manifest(
        manifest_id="man_hm_u1",
        kind=FoundationDatasetKind.TRADING_CALENDAR,
        fmt=SourceFormatKind.NSE_HOLIDAY_MASTER_JSON,
        raw=hm_json,
        rel_path="hm.json",
    )
    ovs = parse_nse_holiday_master_adapter(
        hm_json.decode("utf-8"), manifest=hm_man, is_raw_json=True
    )
    assert len(ovs) == 2
    assert ovs[0].calendar_date == date(2026, 1, 15) and ovs[0].is_trading_day is False
    assert ovs[1].calendar_date == date(2026, 11, 8) and ovs[1].is_trading_day is True

    cal = build_nse_phase134_calendar()
    assert cal.is_trading_day(date(2026, 1, 15)) is False
    assert cal.is_trading_day(date(2026, 11, 8)) is True
    assert cal.is_trading_day(date(2026, 11, 10)) is False

    ca_json = json.dumps(
        {
            "HDFCBANK": [
                {"exDate": "26-Aug-2025", "recDate": "27-Aug-2025", "subject": "Bonus 1:1"},
                {
                    "exDate": "25-Jul-2025",
                    "recDate": "25-Jul-2025",
                    "subject": "Special Dividend - Rs 5 Per Share",
                },
            ],
            "TCS": [
                {"exDate": "24-Nov-2023", "recDate": "25-Nov-2023", "subject": "Buy Back"},
                {
                    "exDate": "16-Jan-2026",
                    "recDate": "17-Jan-2026",
                    "subject": "Interim Dividend Rs 11 Per Share/ Special Dividend Rs 46 Per Share",
                },
            ],
        }
    ).encode("utf-8")
    ca_man = _make_manifest(
        manifest_id="man_ca_u1",
        kind=FoundationDatasetKind.CORPORATE_ACTION,
        fmt=SourceFormatKind.NSE_CORPORATE_ACTIONS_JSON,
        raw=ca_json,
        rel_path="ca.json",
    )
    evs = parse_nse_corporate_actions_adapter(
        ca_json.decode("utf-8"), manifest=ca_man, is_raw_json=True
    )
    assert len(evs) == 3  # Buy Back skipped cleanly
    by_sym_dt = {(e.action.underlying_id, e.action.ex_date): e for e in evs}
    bonus = by_sym_dt[("NSE:EQ:HDFCBANK", date(2025, 8, 26))]
    assert bonus.action.action_type == CorporateActionType.BONUS
    assert bonus.action.multiplier_adjustment_factor == Decimal("2")
    assert bonus.record_date == date(2025, 8, 27)
    tcs_div = by_sym_dt[("NSE:EQ:TCS", date(2026, 1, 16))]
    assert tcs_div.action.action_type == CorporateActionType.EXTRAORDINARY_DIVIDEND
    assert tcs_div.action.cash_adjustment_per_unit == Decimal("57")

    # WindowedCoverageAssessment must reject dishonest continuous or L1 claims
    with pytest.raises(FoundationValidationError, match="continuous_eod_window_complete"):
        WindowedCoverageAssessment(
            window_start_date=date(2026, 10, 1),
            window_end_date=date(2026, 12, 29),
            expected_sessions=60,
            observed_sessions=59,
            missing_session_dates=(date(2026, 11, 8),),
            session_completeness_ratio=Decimal("0.9833"),
            derivatives_rows_in_window=100,
            equity_index_rows_in_window=100,
            india_vix_rows_in_window=59,
            risk_free_rate_observations_in_window=10,
            observed_l1_quotes_in_window=0,
            continuous_eod_window_complete=True,
            ready_for_observed_l1_walk_forward=False,
        )

    with pytest.raises(FoundationValidationError, match="ready_for_observed_l1_walk_forward"):
        WindowedCoverageAssessment(
            window_start_date=date(2026, 10, 1),
            window_end_date=date(2026, 12, 29),
            expected_sessions=60,
            observed_sessions=60,
            missing_session_dates=(),
            session_completeness_ratio=Decimal("1.0000"),
            derivatives_rows_in_window=100,
            equity_index_rows_in_window=100,
            india_vix_rows_in_window=60,
            risk_free_rate_observations_in_window=10,
            observed_l1_quotes_in_window=0,
            continuous_eod_window_complete=True,
            ready_for_observed_l1_walk_forward=True,
        )


def test_audit1_rbi_leap_day_conflicts_revisions_and_corporate_action_splits(
    tmp_path: Path,
) -> None:
    # 1. Leap day inline column header ("Feb. 29") in non-leap year 2026 resolves to 2024
    leap_html = (
        "<html><body><td>Date : Mar 06, 2026</td><table>"
        "<tr><td rowspan='2'>Item/Week Ended</td>"
        "<td rowspan='2'>2024</td><td colspan='5'>2026</td></tr>"
        "<tr><td>Feb. 29</td><td>Feb. 06</td><td>Feb. 13</td>"
        "<td>Feb. 20</td><td>Feb. 27</td><td>Mar. 06</td></tr>"
        "<tr><td>Call Money Rate (Weighted Average)</td>"
        "<td>6.50</td><td>5.20</td><td>5.21</td><td>5.22</td><td>5.23</td><td>5.24</td></tr>"
        "</table></body></html>"
    )
    leap_inline = (
        "<html><body><td>Date : Mar 06, 2026</td><table>"
        "<tr><td>Item/Week Ended</td><td>Feb. 29</td><td>Feb. 06</td><td>Feb. 13</td>"
        "<td>Feb. 20</td><td>Feb. 27</td><td>Mar. 06</td></tr>"
        "<tr><td>Call Money Rate (Weighted Average)</td>"
        "<td>6.50</td><td>5.20</td><td>5.21</td><td>5.22</td><td>5.23</td><td>5.24</td></tr>"
        "</table></body></html>"
    )
    for raw_s, mid in ((leap_html, "m_leap_2r"), (leap_inline, "m_leap_in")):
        l_man = _make_manifest(
            manifest_id=mid,
            kind=FoundationDatasetKind.RISK_FREE_RATE,
            fmt=SourceFormatKind.RBI_WSS_RATES_HTML,
            raw=raw_s.encode("utf-8"),
            rel_path=f"{mid}.html",
        )
        recs = parse_rbi_wss_rates_adapter(raw_s, manifest=l_man, is_raw_html=True)
        assert recs[0].observation_date == date(2024, 2, 29)

    bad_cal_html = (
        "<html><body><td>Date : Mar 06, 2026</td><table>"
        "<tr><td>Item/Week Ended</td><td>Feb. 30</td><td>Feb. 06</td><td>Feb. 13</td>"
        "<td>Feb. 20</td><td>Feb. 27</td><td>Mar. 06</td></tr>"
        "<tr><td>Call Money Rate (Weighted Average)</td>"
        "<td>6.50</td><td>5.20</td><td>5.21</td><td>5.22</td><td>5.23</td><td>5.24</td></tr>"
        "</table></body></html>"
    )
    bad_cal_man = _make_manifest(
        manifest_id="m_bad_cal",
        kind=FoundationDatasetKind.RISK_FREE_RATE,
        fmt=SourceFormatKind.RBI_WSS_RATES_HTML,
        raw=bad_cal_html.encode("utf-8"),
        rel_path="bad_cal.html",
    )
    with pytest.raises(FoundationValidationError, match="Invalid calendar date"):
        parse_rbi_wss_rates_adapter(bad_cal_html, manifest=bad_cal_man, is_raw_html=True)

    # 2. RBI batch: empty list, incomplete manifest, conflicts, revisions & manifest save
    repo = HistoricalFoundationRepository(tmp_path / "rbi_edge")
    pipe = FoundationIngestionPipeline(repo)
    with pytest.raises(FoundationValidationError, match="cannot be empty"):
        pipe.ingest_rbi_wss_html_batch(
            [],
            consolidated_dataset_version="rbi-empty-v1",
            consolidated_manifest_id="man_empty",
        )

    b_a = (
        b"<html><body><td>Date : Dec 18, 2026</td><table>"
        b"<tr><td>Item/Week Ended</td><td>2025</td><td colspan='5'>2026</td></tr>"
        b"<tr><td></td><td>Dec. 19</td><td>Nov. 20</td><td>Nov. 27</td>"
        b"<td>Dec. 04</td><td>Dec. 11</td><td>Dec. 18</td></tr>"
        b"<tr><td>91-Day Treasury Bill (Primary) Yield</td>"
        b"<td>5.40</td><td>6.15</td><td>6.14</td><td>6.13</td><td>6.14</td><td>6.13</td></tr>"
        b"</table></body></html>"
    )
    b_b_conflict = b_a.replace(b"6.13</td></tr>", b"6.20</td></tr>")
    b_c_sameday_rev = b_a.replace(b"6.13</td></tr>", b"6.25</td></tr>")

    pa = tmp_path / "rbi_a.html"
    pb = tmp_path / "rbi_b.html"
    pc = tmp_path / "rbi_c.html"
    pa.write_bytes(b_a)
    pb.write_bytes(b_b_conflict)
    pc.write_bytes(b_c_sameday_rev)

    ma = _make_manifest(
        manifest_id="man_ra",
        kind=FoundationDatasetKind.RISK_FREE_RATE,
        fmt=SourceFormatKind.RBI_WSS_RATES_HTML,
        raw=b_a,
        rel_path="rbi_a.html",
        avail=datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
    )
    mb_same_ts = _make_manifest(
        manifest_id="man_rb",
        kind=FoundationDatasetKind.RISK_FREE_RATE,
        fmt=SourceFormatKind.RBI_WSS_RATES_HTML,
        raw=b_b_conflict,
        rel_path="rbi_b.html",
        avail=datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
    )
    with pytest.raises(FoundationValidationError, match="Conflicting RBI WSS rate values"):
        pipe.ingest_rbi_wss_html_batch(
            [(pa, ma), (pb, mb_same_ts)],
            consolidated_dataset_version="rbi-conf-v1",
            consolidated_manifest_id="man_rbi_conf",
        )

    # Incomplete / invalid SourceManifest fails fail-closed (M6)
    with pytest.raises(IncompleteManifestError):
        SourceManifest(
            manifest_id="man_inc",
            dataset_kind=FoundationDatasetKind.RISK_FREE_RATE,
            source_format=SourceFormatKind.RBI_WSS_RATES_HTML,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            source_identifier="rbi",
            dataset_version="rbi-inc-v1",
            raw_relative_path="../wrong_name.html",
            raw_sha256=compute_bytes_sha256(b_a),
            byte_size=len(b_a),
            retrieved_at_utc=datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
            available_at_utc=datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
            data_origin=DataOrigin.OBSERVED,
            circular_or_doc_reference="Phase 13.4 Incomplete Manifest Test",
        )
    mb_mismatch = SourceManifest(
        manifest_id="man_mis",
        dataset_kind=FoundationDatasetKind.RISK_FREE_RATE,
        source_format=SourceFormatKind.RBI_WSS_RATES_HTML,
        support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
        source_identifier="rbi",
        dataset_version="rbi-mis-v1",
        raw_relative_path="rbi_a.html",
        raw_sha256="0" * 64,
        byte_size=len(b_a),
        retrieved_at_utc=datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
        available_at_utc=datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
        data_origin=DataOrigin.OBSERVED,
        circular_or_doc_reference="Phase 13.4 Mismatched Checksum Test",
    )
    with pytest.raises(RawArchiveIntegrityError):
        pipe.ingest_rbi_wss_html_batch(
            [(pa, mb_mismatch)],
            consolidated_dataset_version="rbi-mis-v1",
            consolidated_manifest_id="man_rbi_mis",
        )

    # Genuine same-day multi-hour revisions persist cleanly + save consolidated manifest
    mb_later = _make_manifest(
        manifest_id="man_rb_h14",
        kind=FoundationDatasetKind.RISK_FREE_RATE,
        fmt=SourceFormatKind.RBI_WSS_RATES_HTML,
        raw=b_b_conflict,
        rel_path="rbi_b.html",
        avail=datetime(2026, 12, 18, 14, 0, tzinfo=UTC),
    )
    mc_later = _make_manifest(
        manifest_id="man_rc_h16",
        kind=FoundationDatasetKind.RISK_FREE_RATE,
        fmt=SourceFormatKind.RBI_WSS_RATES_HTML,
        raw=b_c_sameday_rev,
        rel_path="rbi_c.html",
        avail=datetime(2026, 12, 18, 16, 0, tzinfo=UTC),
    )
    repo_rev = HistoricalFoundationRepository(tmp_path / "rbi_rev")
    pipe_rev = FoundationIngestionPipeline(repo_rev)
    out_rev, recs_rev = pipe_rev.ingest_rbi_wss_html_batch(
        [(pa, ma), (pb, mb_later), (pc, mc_later)],
        consolidated_dataset_version="rbi-sameday-rev-v1",
        consolidated_manifest_id="man_rbi_sameday_rev",
    )
    assert out_rev.ingestion_record.accepted_count == 8  # 6 initial + 2 same-day revisions
    assert out_rev.ingestion_record.persisted_count == 8
    assert repo_rev.foundation_store.get_source_manifest("man_rbi_sameday_rev") is not None
    rev_ids = {r.rate_id for r in recs_rev if r.observation_date == date(2026, 12, 18)}
    assert len(rev_ids) == 3

    # 3. Corporate actions: SPLIT face value, DEMERGER None, Bonus 0:0 error, same-day distinct
    split_subj = "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share"
    ca_ok_json = json.dumps(
        {
            "RELIANCE": [
                {"exDate": "20-Jul-2023", "recDate": "20-Jul-2023", "subject": "Demerger"},
            ],
            "SPLITCO": [
                {
                    "exDate": "01-Jul-2026",
                    "recDate": "01-Jul-2026",
                    "subject": split_subj,
                },
                {
                    "exDate": "01-Jul-2026",
                    "recDate": "01-Jul-2026",
                    "subject": "Dividend - Rs 5 Per Share",
                },
                {
                    "exDate": "01-Jul-2026",
                    "recDate": "01-Jul-2026",
                    "subject": "Interim Dividend - Rs 2 Per Share",
                },
            ],
        }
    ).encode("utf-8")
    ca_man = _make_manifest(
        manifest_id="man_ca_split",
        kind=FoundationDatasetKind.CORPORATE_ACTION,
        fmt=SourceFormatKind.NSE_CORPORATE_ACTIONS_JSON,
        raw=ca_ok_json,
        rel_path="ca_split.json",
    )
    ca_evs = parse_nse_corporate_actions_adapter(
        ca_ok_json.decode("utf-8"), manifest=ca_man, is_raw_json=True
    )
    assert len(ca_evs) == 4
    split_ev = next(e for e in ca_evs if e.action.action_type == CorporateActionType.SPLIT)
    assert split_ev.action.price_adjustment_factor == Decimal("0.2")
    assert split_ev.action.strike_adjustment_factor == Decimal("0.2")
    assert split_ev.action.multiplier_adjustment_factor == Decimal("5")
    demerger_ev = next(e for e in ca_evs if e.action.action_type == CorporateActionType.DEMERGER)
    assert demerger_ev.action.price_adjustment_factor is None
    assert demerger_ev.action.multiplier_adjustment_factor is None
    div_ids = {
        e.action.corporate_action_id
        for e in ca_evs
        if e.action.action_type == CorporateActionType.ORDINARY_DIVIDEND
    }
    assert len(div_ids) == 2

    for bad_subj in ("Bonus 0:0", "Face Value Split Without Numbers"):
        bad_ca = json.dumps(
            {"BAD": [{"exDate": "01-Jul-2026", "recDate": "01-Jul-2026", "subject": bad_subj}]}
        ).encode("utf-8")
        bad_man = _make_manifest(
            manifest_id="man_ca_bad",
            kind=FoundationDatasetKind.CORPORATE_ACTION,
            fmt=SourceFormatKind.NSE_CORPORATE_ACTIONS_JSON,
            raw=bad_ca,
            rel_path="ca_bad.json",
        )
        with pytest.raises(FoundationValidationError):
            parse_nse_corporate_actions_adapter(
                bad_ca.decode("utf-8"), manifest=bad_man, is_raw_json=True
            )

    # 4. Corrupt/negative SQLite derivative price fails assess_dataset_quality
    repo_bad_px = HistoricalFoundationRepository(tmp_path / "bad_px")
    with repo_bad_px.foundation_store._transaction() as conn:
        bad_payload = {
            "available_at_utc": "2026-10-01T13:00:00Z",
            "canonical_contract_id": "NSE:OPT:NIFTY:20261008:CE:25000",
            "close": "-1.00",
            "contracts_traded": "10",
            "currency": "INR",
            "dataset_version": "nse-fo-20261001-v1",
            "expiration_date": "2026-10-08",
            "high_price": "10.00",
            "lot_size": "65",
            "low_price": "5.00",
            "open_interest": "100",
            "open_price": "8.00",
            "option_type": "CE",
            "provenance": {
                "data_origin": "EXCHANGE_SETTLEMENT",
                "dataset_id": "nse-fo-20261001-v1",
                "raw_checksum_sha256": "a" * 64,
                "source": "nse_fo_bhavcopy",
            },
            "settlement_price": "9.00",
            "strike_price": "25000",
            "trade_date": "2026-10-01",
            "underlying_symbol": "NIFTY",
        }
        sha = compute_foundation_sha256(bad_payload)
        conn.execute(
            "INSERT INTO derivatives_bhavcopy (record_key, canonical_contract_id, "
            "underlying_symbol, trade_date_int, avail_ts_us, dataset_version, "
            "content_sha256, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "bad_px_key",
                "NSE:OPT:NIFTY:20261008:CE:25000",
                "NIFTY",
                20261001,
                1790859600000000,
                "nse-fo-20261001-v1",
                sha,
                json.dumps(bad_payload, sort_keys=True),
            ),
        )
    q_bad_px = assess_dataset_quality(
        repo_bad_px,
        report_id="q_bad_px",
        calendar=build_nse_phase134_calendar(),
        generated_at_utc=datetime(2026, 12, 30, tzinfo=UTC),
    )
    assert q_bad_px.metrics.invalid_price_count >= 1
    assert q_bad_px.ready_for_structural_parser_and_regime_research is False
    assert q_bad_px.ready_for_observed_l1_backtesting is False
