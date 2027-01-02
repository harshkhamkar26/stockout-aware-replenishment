# Live External Covariates (`Open-Meteo` + `Nager.Date`)

`src/replenishment/external_covariates.py` adds zero-dependency live weather and holiday covariates verified via [apipulse-workbench](https://github.com/harshkhamkar26/apipulse-workbench).

## Verified Sources (No API Key Required)
- **Open-Meteo Forecast API** (`200 OK`, JSON) — daily min/max temperature, precipitation sum, and weather codes.
- **Nager.Date Public Holidays API** (`200 OK`, JSON) — national holiday events for demand-spike indicators.

## Quick Usage

```python
from replenishment.external_covariates import (
    build_planning_calendar_features,
    fetch_public_holidays,
    fetch_weather_covariates,
)

weather = fetch_weather_covariates(19.076, 72.8777, forecast_days=7)
holidays = fetch_public_holidays(2027, country_code="US")
features = build_planning_calendar_features([w.date for w in weather], weather, holidays)
```

> Tip: For shared TTL caching across multiple local projects, you can also run `apipulse-workbench` and query `/v1/weather` and `/v1/calendar/holidays`.
