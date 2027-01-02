"""Unit tests for live external covariate helpers (weather + holiday calendar)."""

from __future__ import annotations

import pytest

from replenishment.external_covariates import (
    DailyWeatherCovariate,
    HolidayEvent,
    build_planning_calendar_features,
    clear_covariate_cache,
    fetch_public_holidays,
    fetch_weather_covariates,
)


def setup_function() -> None:
    clear_covariate_cache()


def test_fetch_weather_covariates_parses_and_caches() -> None:
    calls: list[str] = []

    def fake_fetch(url: str, timeout: float) -> dict:
        calls.append(url)
        return {
            "daily": {
                "time": ["2027-01-03", "2027-01-04"],
                "temperature_2m_max": [29.4, 30.1],
                "temperature_2m_min": [21.2, 22.0],
                "precipitation_sum": [0.0, 14.5],
                "weather_code": [1, 63],
            }
        }

    first = fetch_weather_covariates(19.076, 72.8777, forecast_days=2, fetcher=fake_fetch)
    second = fetch_weather_covariates(19.076, 72.8777, forecast_days=2, fetcher=fake_fetch)

    assert len(calls) == 1
    assert first == second
    assert first[1] == DailyWeatherCovariate(
        date="2027-01-04",
        temp_max_c=30.1,
        temp_min_c=22.0,
        precipitation_mm=14.5,
        weather_code=63,
    )


def test_fetch_public_holidays_validates_country_code() -> None:
    with pytest.raises(ValueError, match="2-letter ISO"):
        fetch_public_holidays(2027, "INDIA")


def test_fetch_public_holidays_parses_events() -> None:
    def fake_fetch(url: str, timeout: float) -> list[dict]:
        assert url.endswith("/2027/US")
        return [
            {
                "date": "2027-01-01",
                "name": "New Year's Day",
                "localName": "New Year's Day",
                "countryCode": "US",
                "global": True,
            }
        ]

    events = fetch_public_holidays(2027, "us", fetcher=fake_fetch)
    assert events == [
        HolidayEvent(
            date="2027-01-01",
            name="New Year's Day",
            local_name="New Year's Day",
            country_code="US",
            is_global=True,
        )
    ]


def test_build_planning_calendar_features_flags_holiday_and_heavy_rain() -> None:
    weather = [
        DailyWeatherCovariate("2027-01-01", 28.0, 20.0, 2.0, 2),
        DailyWeatherCovariate("2027-01-02", 26.5, 19.5, 18.2, 65),
    ]
    holidays = [HolidayEvent("2027-01-01", "New Year's Day", "New Year's Day", "US", True)]

    rows = build_planning_calendar_features(
        ["2027-01-01", "2027-01-02", "2027-01-03"],
        weather,
        holidays,
        heavy_rain_threshold_mm=10.0,
    )

    assert rows[0]["is_holiday"] is True
    assert rows[0]["heavy_rain_flag"] is False
    assert rows[1]["is_holiday"] is False
    assert rows[1]["heavy_rain_flag"] is True
    assert rows[2]["temp_max_c"] is None
    assert rows[2]["is_holiday"] is False
