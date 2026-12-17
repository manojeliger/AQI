"""Client for fetching live city coordinates and pollutant measurements from Open-Meteo."""

from __future__ import annotations

from datetime import date
from typing import Any

import httpx

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

# India CPCB 24-hour / 8-hour reference levels (ug/m3) used to identify prominent pollutants
CPCB_REFERENCE_LEVELS = {
    "PM2.5": 60.0,
    "PM10": 100.0,
    "NO2": 80.0,
    "SO2": 80.0,
    "O3": 100.0,
    "CO": 2000.0,
    "NH3": 400.0,
}


def derive_prominent_pollutants(pollutants: dict[str, float | None]) -> str:
    """Select the top 1-2 dominant pollutants relative to CPCB reference thresholds."""
    scored: list[tuple[float, str]] = []
    for name, ref in CPCB_REFERENCE_LEVELS.items():
        val = pollutants.get(name)
        if val is not None and val > 0:
            scored.append((val / ref, name))

    if not scored:
        return "PM10"

    scored.sort(key=lambda item: item[0], reverse=True)
    top_names = [scored[0][1]]
    if len(scored) > 1 and scored[1][0] >= 0.7 * scored[0][0]:
        top_names.append(scored[1][1])
    return ",".join(top_names)


async def fetch_city_pollutants(city: str, timeout: float = 10.0) -> dict[str, Any]:
    """Resolve a city name to coordinates and fetch current pollutant measurements."""
    cleaned_city = city.strip()
    if not cleaned_city:
        raise ValueError("City name must not be empty.")

    async with httpx.AsyncClient(timeout=timeout) as client:
        geo_resp = await client.get(
            GEOCODING_URL,
            params={
                "name": cleaned_city,
                "count": 1,
                "language": "en",
                "format": "json",
            },
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()

        results = geo_data.get("results") or []
        if not results:
            raise LookupError(f"Could not find location '{cleaned_city}'.")

        loc = results[0]
        lat = float(loc["latitude"])
        lon = float(loc["longitude"])
        resolved_city = str(loc.get("name") or cleaned_city)
        resolved_state = str(loc.get("admin1") or loc.get("country") or "UNKNOWN")
        resolved_country = str(loc.get("country") or "")

        aq_resp = await client.get(
            AIR_QUALITY_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,ammonia",
            },
        )
        aq_resp.raise_for_status()
        aq_data = aq_resp.json()

    current = aq_data.get("current") or {}
    pollutants: dict[str, float | None] = {
        "PM2.5": _safe_float(current.get("pm2_5")),
        "PM10": _safe_float(current.get("pm10")),
        "NO2": _safe_float(current.get("nitrogen_dioxide")),
        "SO2": _safe_float(current.get("sulphur_dioxide")),
        "CO": _safe_float(current.get("carbon_monoxide")),
        "O3": _safe_float(current.get("ozone")),
        "NH3": _safe_float(current.get("ammonia")),
    }

    if all(v is None for v in pollutants.values()):
        raise LookupError(
            f"Air quality measurements are currently unavailable for '{resolved_city}'."
        )

    prominent = derive_prominent_pollutants(pollutants)

    return {
        "city": resolved_city,
        "state": resolved_state,
        "country": resolved_country,
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "date": date.today().isoformat(),
        "pollutants": pollutants,
        "prominent_pollutants": prominent,
    }


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return round(float(val), 2)
    except (TypeError, ValueError):
        return None
