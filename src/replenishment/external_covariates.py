"""Zero-dependency live external covariates for perishable replenishment planning.

Fetches live-verified no-auth signals documented in ApiPulse Workbench:
- Open-Meteo weather forecasts (temperature, precipitation, wind)
- Nager.Date public holiday calendars (demand-spike indicators)

Both helpers support injectable ``fetcher`` callables for deterministic unit
testing and optional in-memory TTL caching to avoid upstream throttling.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

USER_AGENT = "stockout-aware-replenishment/0.1"
JsonFetcher = Callable[[str, float], Any]


def default_json_fetcher(url: str, timeout: float = 12.0) -> Any:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


@dataclass(frozen=True)
class DailyWeatherCovariate:
    date: str
    temp_max_c: float
    temp_min_c: float
    precipitation_mm: float
    weather_code: int


@dataclass(frozen=True)
class HolidayEvent:
    date: str
    name: str
    local_name: str
    country_code: str
    is_global: bool


class _TtlCache:
    def __init__(self) -> None:
        self._store: dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Any | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.monotonic() > expires_at:
            self._store.pop(key, None)
            return None
        return value

    def set(self, key: str, value: Any, ttl_seconds: float) -> None:
        self._store[key] = (time.monotonic() + ttl_seconds, value)


_CACHE = _TtlCache()


def fetch_weather_covariates(
    latitude: float,
    longitude: float,
    forecast_days: int = 7,
    *,
    timeout: float = 12.0,
    ttl_seconds: float = 600.0,
    fetcher: JsonFetcher = default_json_fetcher,
    use_cache: bool = True,
) -> list[DailyWeatherCovariate]:
    """Return daily Open-Meteo weather covariates for a store/warehouse location."""
    days = max(1, min(14, int(forecast_days)))
    cache_key = f"wx:{latitude:.4f}:{longitude:.4f}:{days}"
    if use_cache:
        hit = _CACHE.get(cache_key)
        if hit is not None:
            return hit

    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={latitude}&longitude={longitude}"
        "&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum"
        f"&timezone=auto&forecast_days={days}"
    )
    payload = fetcher(url, timeout)
    daily = payload.get("daily") or {}
    dates = daily.get("time") or []
    max_t = daily.get("temperature_2m_max") or []
    min_t = daily.get("temperature_2m_min") or []
    precip = daily.get("precipitation_sum") or []
    codes = daily.get("weather_code") or []

    rows = [
        DailyWeatherCovariate(
            date=str(dates[i]),
            temp_max_c=float(max_t[i]),
            temp_min_c=float(min_t[i]),
            precipitation_mm=float(precip[i]),
            weather_code=int(codes[i]),
        )
        for i in range(min(len(dates), len(max_t), len(min_t), len(precip), len(codes)))
    ]
    if use_cache:
        _CACHE.set(cache_key, rows, ttl_seconds)
    return rows


def fetch_public_holidays(
    year: int,
    country_code: str = "US",
    *,
    timeout: float = 12.0,
    ttl_seconds: float = 86400.0,
    fetcher: JsonFetcher = default_json_fetcher,
    use_cache: bool = True,
) -> list[HolidayEvent]:
    """Return public holidays for ``year`` and ISO 3166-1 alpha-2 ``country_code``."""
    cc = country_code.strip().upper()
    if len(cc) != 2 or not cc.isalpha():
        raise ValueError(f"Expected 2-letter ISO country code, got: {country_code!r}")

    cache_key = f"hol:{year}:{cc}"
    if use_cache:
        hit = _CACHE.get(cache_key)
        if hit is not None:
            return hit

    url = f"https://date.nager.at/api/v3/PublicHolidays/{int(year)}/{urllib.parse.quote(cc)}"
    payload = fetcher(url, timeout)
    if not isinstance(payload, list):
        raise ValueError("Unexpected Nager.Date payload; expected a list of holidays")

    events = [
        HolidayEvent(
            date=str(row["date"]),
            name=str(row["name"]),
            local_name=str(row.get("localName", row["name"])),
            country_code=str(row.get("countryCode", cc)),
            is_global=bool(row.get("global", True)),
        )
        for row in payload
    ]
    if use_cache:
        _CACHE.set(cache_key, events, ttl_seconds)
    return events


def build_planning_calendar_features(
    dates: list[str],
    weather_rows: list[DailyWeatherCovariate],
    holidays: list[HolidayEvent],
    *,
    heavy_rain_threshold_mm: float = 10.0,
) -> list[dict[str, Any]]:
    """Join weather and holiday covariates onto a list of YYYY-MM-DD planning dates."""
    wx_by_date = {w.date: w for w in weather_rows}
    hol_by_date = {h.date: h for h in holidays}
    features: list[dict[str, Any]] = []
    for d in dates:
        wx = wx_by_date.get(d)
        hol = hol_by_date.get(d)
        precip = wx.precipitation_mm if wx else 0.0
        features.append(
            {
                "date": d,
                "is_holiday": hol is not None,
                "holiday_name": hol.name if hol else None,
                "temp_max_c": wx.temp_max_c if wx else None,
                "temp_min_c": wx.temp_min_c if wx else None,
                "precipitation_mm": precip if wx else None,
                "heavy_rain_flag": bool(wx and precip >= heavy_rain_threshold_mm),
            }
        )
    return features


def clear_covariate_cache() -> None:
    """Clear the in-memory covariate cache (useful in tests and scheduled refreshes)."""
    _CACHE._store.clear()
