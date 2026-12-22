"""Validation, DST timezone conversion, unit conversion, grid binning, compatibility gate, and secret redaction."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from zoneinfo import ZoneInfo

_SENSITIVE_PARAM_RE = re.compile(r"(key|token|secret|password|apikey|auth)", re.IGNORECASE)


def redact_secrets_in_url(url: str) -> str:
    """Redact API keys/tokens from query parameters before logging."""
    try:
        parts = urlsplit(url)
        if not parts.query:
            return url
        clean_params = [
            (k, "REDACTED" if _SENSITIVE_PARAM_RE.search(k) else v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
        ]
        return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(clean_params), parts.fragment))
    except Exception:
        return "<invalid-url>"


def local_naive_to_utc(local_iso: str, source_tz: str) -> tuple[str, str]:
    """Convert a timezone-naive local ISO timestamp to (timestamp_utc_iso, local_iso_normalized).

    Uses Python's zoneinfo database (e.g., America/Los_Angeles handles PST/PDT cleanly).
    """
    tz = ZoneInfo(source_tz)
    naive = datetime.fromisoformat(local_iso.replace(" ", "T"))
    if naive.tzinfo is not None:
        dt_utc = naive.astimezone(timezone.utc)
        dt_local = dt_utc.astimezone(tz)
        return dt_utc.isoformat().replace("+00:00", "Z"), dt_local.replace(tzinfo=None).isoformat()
    dt_local = naive.replace(tzinfo=tz, fold=0)
    dt_utc = dt_local.astimezone(timezone.utc)
    return dt_utc.isoformat().replace("+00:00", "Z"), naive.isoformat()


def utc_to_local_naive(utc_iso: str, source_tz: str) -> str:
    """Convert a UTC ISO timestamp (with Z or +00:00) to timezone-naive local ISO string."""
    tz = ZoneInfo(source_tz)
    dt = datetime.fromisoformat(utc_iso.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(tz).replace(tzinfo=None).isoformat()


def convert_speed(value: float | None, native_unit: str, target_unit: str) -> float | None:
    """Exact unit conversion for speed readings. Raises ValueError for unsupported pairs."""
    if value is None:
        return None
    if native_unit == target_unit:
        return float(value)
    if native_unit == "mph" and target_unit == "km/h":
        return float(value) * 1.609344
    if native_unit == "km/h" and target_unit == "mph":
        return float(value) / 1.609344
    if native_unit == "m/s" and target_unit == "km/h":
        return float(value) * 3.6
    if native_unit == "m/s" and target_unit == "mph":
        return float(value) * 3.6 / 1.609344
    raise ValueError(f"Unsupported unit conversion: {native_unit!r} -> {target_unit!r}")


def bin_to_sampling_grid(
    dt_utc: datetime, interval_minutes: int = 5, tolerance_seconds: int = 60
) -> datetime | None:
    """Snap a UTC timestamp to the nearest sampling grid slot if within tolerance_seconds."""
    step = interval_minutes * 60
    epoch = dt_utc.timestamp()
    nearest = round(epoch / step) * step
    if abs(epoch - nearest) > tolerance_seconds:
        return None
    return datetime.fromtimestamp(nearest, tz=timezone.utc)


def validate_observation_speed(
    raw_speed: Any,
    allow_zero_or_negative: bool = False,
    min_plausible: float = 0.0,
    max_plausible: float = 120.0,
) -> tuple[float | None, bool, str]:
    """Validate raw provider speed. Returns (normalized_speed_or_none, observed_bool, quality_status)."""
    if raw_speed is None:
        return None, False, "missing"
    try:
        val = float(raw_speed)
    except (TypeError, ValueError):
        return None, False, "invalid_non_numeric"
    if not math.isfinite(val):
        return None, False, "invalid_non_finite"
    if val <= 0.0 and not allow_zero_or_negative:
        return None, False, "missing_zero_or_negative"
    if val < min_plausible or val > max_plausible:
        return val, True, "implausible_range"
    return val, True, "ok"


@dataclass(frozen=True)
class CompatibilityResult:
    compatible: bool
    reason: str
    checks: dict[str, bool]


def check_compatibility_gate(
    source_meta: dict[str, Any],
    valid_training_sensors: set[str],
    source_sensors: set[str],
    expected_interval_minutes: int = 5,
    expected_geography: str = "los_angeles_metr_la",
    expected_semantics: str = "loop_detector_5min_speed",
) -> CompatibilityResult:
    """Enforce the 4-part compatibility gate strictly."""
    semantics_ok = (
        source_meta.get("semantics") == expected_semantics
        and int(source_meta.get("sampling_interval_minutes", -1)) == expected_interval_minutes
    )
    units_ok = source_meta.get("native_unit") in {
        "mph",
        "km/h",
        "m/s",
        "speed_units_unverified",
    } and source_meta.get("native_unit") == source_meta.get("normalized_unit")
    sensors_ok = len(source_sensors) > 0 and source_sensors.issubset(valid_training_sensors)
    geo_ok = source_meta.get("geography") == expected_geography

    checks = {
        "semantics_and_interval": semantics_ok,
        "units_known_or_exact": units_ok,
        "sensor_mapping_verified": sensors_ok,
        "geography_matches": geo_ok,
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        return CompatibilityResult(
            compatible=False,
            reason=f"model not validated for this source (failed: {', '.join(failed)})",
            checks=checks,
        )
    return CompatibilityResult(
        compatible=True,
        reason="All 4 compatibility-gate checks passed.",
        checks=checks,
    )
