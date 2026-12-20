"""Reusable data acquisition and validation script for Urban Intelligence.

Downloads verified public files to `<filename>.part` and renames them only
after successful completion. Raw files are kept unchanged.

Security note:
    Pickle files (`.pkl`) are ONLY downloaded and stored. They are never
    loaded or unpickled in Phase 1 because unpickling can execute arbitrary
    code.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.data.loader import read_legacy_pandas_hdf5
from src.utils.config import (
    get_project_paths,
    load_config,
    resolve_path,
)

logger = logging.getLogger(__name__)


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file without loading it all into RAM."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def validate_hdf5_file(
    file_path: Path,
    expected_key: str | None = None,
    expected_shape: list[int] | tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Validate that an HDF5 file is non-empty, opens cleanly, and matches metadata.

    Returns a dictionary with validation status and observed metadata.
    """
    if not file_path.is_file():
        return {"valid": False, "error": f"File does not exist: {file_path}"}

    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        return {"valid": False, "error": f"File is empty: {file_path}"}

    try:
        with pd.HDFStore(file_path, mode="r") as store:
            keys = store.keys()
            if not keys:
                return {"valid": False, "error": f"No HDF5 keys found in {file_path}"}

            if expected_key is not None:
                normalized_expected = (
                    expected_key if expected_key.startswith("/") else f"/{expected_key}"
                )
                if normalized_expected not in keys:
                    return {
                        "valid": False,
                        "error": (
                            f"Expected key '{normalized_expected}' not found in {file_path}. "
                            f"Available keys: {keys}"
                        ),
                    }
                selected_key = normalized_expected
            else:
                selected_key = keys[0]

            df = store.get(selected_key)
            observed_shape = list(df.shape)
    except TypeError as exc:
        if "bytes-like object is required" not in str(exc):
            return {"valid": False, "error": f"Failed to open HDF5 file {file_path}: {exc}"}
        try:
            df, selected_key, keys = read_legacy_pandas_hdf5(
                file_path, key=expected_key
            )
            observed_shape = list(df.shape)
        except Exception as fallback_exc:
            return {
                "valid": False,
                "error": f"Failed to open HDF5 file {file_path}: {fallback_exc}",
            }
    except Exception as exc:
        return {"valid": False, "error": f"Failed to open HDF5 file {file_path}: {exc}"}

    if expected_shape is not None and observed_shape != list(expected_shape):
        return {
            "valid": False,
            "error": (
                f"Shape mismatch in {file_path}: expected {list(expected_shape)}, "
                f"got {observed_shape}"
            ),
            "keys": keys,
            "shape": observed_shape,
        }

    return {
        "valid": True,
        "size_bytes": size_bytes,
        "keys": keys,
        "selected_key": selected_key,
        "shape": observed_shape,
    }


def validate_non_empty_file(file_path: Path) -> dict[str, Any]:
    """Validate that a non-HDF5 file (CSV, TXT, or PKL) exists and is non-empty."""
    if not file_path.is_file():
        return {"valid": False, "error": f"File does not exist: {file_path}"}

    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        return {"valid": False, "error": f"File is empty: {file_path}"}

    return {"valid": True, "size_bytes": size_bytes}


def download_file(
    url: str,
    dest_path: Path,
    timeout_seconds: int = 60,
    chunk_size_bytes: int = 1024 * 1024,
) -> Path:
    """Download `url` to `<dest_path>.part` and atomically rename on success.

    Rejects HTML responses (e.g., login/confirmation pages) instead of saving
    them as data files.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(f"{dest_path.name}.part")

    try:
        with requests.get(url, stream=True, timeout=timeout_seconds) as response:
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "").lower()
            if "text/html" in content_type:
                raise RuntimeError(
                    f"Download blocked or redirected to HTML page ({content_type}) at {url}. "
                    "Manual download is required."
                )

            with part_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=chunk_size_bytes):
                    if chunk:
                        handle.write(chunk)

        if not part_path.is_file() or part_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded file is empty from {url}")

        part_path.replace(dest_path)
        return dest_path
    except Exception:
        if part_path.exists():
            part_path.unlink(missing_ok=True)
        raise


def write_checksum_report(
    records: list[dict[str, Any]],
    report_path: Path,
) -> None:
    """Write locally generated SHA-256 checksums to a Markdown report."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "# Local File Checksums (SHA-256)",
        "",
        f"Generated at: `{timestamp}`",
        "",
        "> **Note:** Every hash below is **locally generated, not an official checksum**.",
        "> The upstream DCRNN repository does not publish official SHA-256 digests for these files.",
        "",
        "| File | Category | Size (bytes) | SHA-256 (locally generated, not an official checksum) |",
        "| :--- | :--- | ---: | :--- |",
    ]

    for rec in records:
        lines.append(
            f"| `{rec['relative_path']}` | {rec['category']} | {rec['size_bytes']} | `{rec['sha256']}` |"
        )

    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def acquire_datasets(
    config: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run dataset and sensor metadata acquisition based on config.yaml.

    Returns a structured summary dictionary with statuses for all configured files.
    """
    cfg = config if config is not None else load_config()
    paths = get_project_paths(cfg, base_dir=base_dir)
    raw_dir = paths["raw_dir"]
    sensor_graph_dir = paths["sensor_graph_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    sensor_graph_dir.mkdir(parents=True, exist_ok=True)

    acq_cfg = cfg["acquisition"]
    timeout = int(acq_cfg.get("timeout_seconds", 60))
    chunk_size = int(acq_cfg.get("chunk_size_bytes", 1024 * 1024))
    checksum_path = resolve_path(
        acq_cfg.get("checksum_report", "docs/checksums.md"),
        base_dir=base_dir,
    )

    summary: dict[str, Any] = {
        "datasets": {},
        "sensor_metadata": {},
        "manual_required": [],
    }
    checksum_records: list[dict[str, Any]] = []

    for ds_key, ds_cfg in cfg["datasets"].items():
        # 1. Primary HDF5 traffic dataset file.
        h5_path = raw_dir / ds_cfg["filename"]
        expected_key = ds_cfg.get("hdf5_key")
        expected_shape = ds_cfg.get("expected_shape")

        if h5_path.is_file():
            validation = validate_hdf5_file(h5_path, expected_key, expected_shape)
            if validation["valid"]:
                logger.info("Skipping already valid dataset file: %s", h5_path)
                sha256 = compute_sha256(h5_path, chunk_size=chunk_size)
                summary["datasets"][ds_key] = {
                    "status": "present_valid",
                    "path": str(h5_path),
                    "validation": validation,
                    "sha256": sha256,
                }
                checksum_records.append(
                    {
                        "relative_path": f"{cfg['paths']['raw_dir']}/{ds_cfg['filename']}",
                        "category": f"{ds_cfg['name']} HDF5",
                        "size_bytes": validation["size_bytes"],
                        "sha256": sha256,
                    }
                )
            else:
                logger.warning("Existing file failed validation: %s (%s)", h5_path, validation["error"])
                summary["datasets"][ds_key] = {
                    "status": "present_invalid",
                    "path": str(h5_path),
                    "validation": validation,
                }
        else:
            download_url = ds_cfg.get("download_url")
            if download_url:
                try:
                    logger.info("Downloading %s from %s", ds_cfg["filename"], download_url)
                    download_file(download_url, h5_path, timeout_seconds=timeout, chunk_size_bytes=chunk_size)
                    validation = validate_hdf5_file(h5_path, expected_key, expected_shape)
                    if not validation["valid"]:
                        summary["datasets"][ds_key] = {
                            "status": "downloaded_invalid",
                            "path": str(h5_path),
                            "validation": validation,
                        }
                    else:
                        sha256 = compute_sha256(h5_path, chunk_size=chunk_size)
                        summary["datasets"][ds_key] = {
                            "status": "downloaded_valid",
                            "path": str(h5_path),
                            "validation": validation,
                            "sha256": sha256,
                        }
                        checksum_records.append(
                            {
                                "relative_path": f"{cfg['paths']['raw_dir']}/{ds_cfg['filename']}",
                                "category": f"{ds_cfg['name']} HDF5",
                                "size_bytes": validation["size_bytes"],
                                "sha256": sha256,
                            }
                        )
                except Exception as exc:
                    logger.error("Automated download failed for %s: %s", ds_cfg["filename"], exc)
                    summary["datasets"][ds_key] = {
                        "status": "download_failed",
                        "path": str(h5_path),
                        "error": str(exc),
                        "manual_source_url": ds_cfg.get("manual_source_url"),
                    }
                    summary["manual_required"].append(
                        {
                            "dataset": ds_cfg["name"],
                            "filename": ds_cfg["filename"],
                            "target_dir": str(raw_dir),
                            "source_url": ds_cfg.get("manual_source_url"),
                            "reason": str(exc),
                        }
                    )
            else:
                reason = (
                    "No direct automated download URL configured; upstream DCRNN "
                    "hosts this file in a Google Drive folder requiring a browser."
                )
                summary["datasets"][ds_key] = {
                    "status": "manual_download_required",
                    "path": str(h5_path),
                    "manual_source_url": ds_cfg.get("manual_source_url"),
                    "reason": reason,
                }
                summary["manual_required"].append(
                    {
                        "dataset": ds_cfg["name"],
                        "filename": ds_cfg["filename"],
                        "target_dir": str(raw_dir),
                        "source_url": ds_cfg.get("manual_source_url"),
                        "reason": reason,
                    }
                )

        # 2. Sensor metadata and adjacency files (never unpickle .pkl files).
        for meta in ds_cfg.get("sensor_metadata_files", []):
            meta_name = meta["name"]
            meta_url = meta["url"]
            meta_path = sensor_graph_dir / meta_name
            is_pickle = bool(meta.get("is_pickle", False)) or meta_name.endswith(".pkl")

            if meta_path.is_file():
                validation = validate_non_empty_file(meta_path)
                if validation["valid"]:
                    logger.info("Skipping already present metadata file: %s", meta_path)
                    sha256 = compute_sha256(meta_path, chunk_size=chunk_size)
                    summary["sensor_metadata"][meta_name] = {
                        "status": "present_valid",
                        "path": str(meta_path),
                        "size_bytes": validation["size_bytes"],
                        "is_pickle": is_pickle,
                        "sha256": sha256,
                    }
                    checksum_records.append(
                        {
                            "relative_path": f"{cfg['paths']['sensor_graph_dir']}/{meta_name}",
                            "category": f"{ds_cfg['name']} sensor metadata" + (" (stored, not unpickled)" if is_pickle else ""),
                            "size_bytes": validation["size_bytes"],
                            "sha256": sha256,
                        }
                    )
                    continue

            try:
                logger.info("Downloading metadata %s from %s", meta_name, meta_url)
                download_file(meta_url, meta_path, timeout_seconds=timeout, chunk_size_bytes=chunk_size)
                validation = validate_non_empty_file(meta_path)
                if not validation["valid"]:
                    raise RuntimeError(validation["error"])
                sha256 = compute_sha256(meta_path, chunk_size=chunk_size)
                summary["sensor_metadata"][meta_name] = {
                    "status": "downloaded_valid",
                    "path": str(meta_path),
                    "size_bytes": validation["size_bytes"],
                    "is_pickle": is_pickle,
                    "sha256": sha256,
                }
                checksum_records.append(
                    {
                        "relative_path": f"{cfg['paths']['sensor_graph_dir']}/{meta_name}",
                        "category": f"{ds_cfg['name']} sensor metadata" + (" (stored, not unpickled)" if is_pickle else ""),
                        "size_bytes": validation["size_bytes"],
                        "sha256": sha256,
                    }
                )
            except Exception as exc:
                logger.error("Failed to download metadata %s: %s", meta_name, exc)
                summary["sensor_metadata"][meta_name] = {
                    "status": "download_failed",
                    "path": str(meta_path),
                    "error": str(exc),
                    "is_pickle": is_pickle,
                }

    if checksum_records:
        write_checksum_report(checksum_records, checksum_path)

    return summary


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    summary = acquire_datasets()

    print("\n=== Dataset Acquisition Summary ===")
    for key, info in summary["datasets"].items():
        print(f"- {key}: {info['status']} ({info['path']})")

    print("\n=== Sensor Metadata Summary ===")
    for name, info in summary["sensor_metadata"].items():
        note = " [pickle stored only, NOT loaded]" if info.get("is_pickle") else ""
        print(f"- {name}: {info['status']} ({info.get('size_bytes', 0)} bytes){note}")

    if summary["manual_required"]:
        print("\n=== Manual Download Required ===")
        for item in summary["manual_required"]:
            print(
                f"- {item['dataset']}: download '{item['filename']}' from "
                f"{item['source_url']} and place in {item['target_dir']}"
            )


if __name__ == "__main__":
    main()
