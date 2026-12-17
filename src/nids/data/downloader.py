"""Dataset download and checksum verification utilities."""

from __future__ import annotations

import hashlib
import json
import logging
import zipfile
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

from nids.config import load_yaml_config, resolve_project_path

logger = logging.getLogger(__name__)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_file_with_fallback(
    urls: list[str],
    dest_path: Path,
    timeout: int = 60,
    min_bytes: int = 100,
) -> tuple[str, str]:
    """Download a file trying each candidate URL in order; returns (used_url, sha256)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size >= min_bytes:
        logger.info("Using existing file %s (%d bytes)", dest_path, dest_path.stat().st_size)
        return "cached_local", sha256_file(dest_path)

    last_error: Exception | None = None
    for url in urls:
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
        try:
            logger.info("Downloading %s -> %s", url, dest_path)
            with requests.get(url, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
                with tmp_path.open("wb") as out, tqdm(
                    total=total if total > 0 else None,
                    unit="B",
                    unit_scale=True,
                    desc=dest_path.name,
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            out.write(chunk)
                            pbar.update(len(chunk))
            if tmp_path.stat().st_size < min_bytes:
                raise ValueError(f"Downloaded file too small ({tmp_path.stat().st_size} bytes)")
            tmp_path.replace(dest_path)
            return url, sha256_file(dest_path)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("Failed downloading from %s: %s", url, exc)
            if tmp_path.exists():
                tmp_path.unlink()

    raise RuntimeError(f"All download mirrors failed for {dest_path.name}: {last_error}")


def download_nsl_kdd(config_path: str | Path = "configs/nsl_kdd.yaml") -> dict[str, Any]:
    """Download NSL-KDD train/test files and write checksum manifest."""
    cfg = load_yaml_config(config_path)["dataset"]
    raw_dir = resolve_project_path(cfg["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {"dataset": "nsl_kdd", "files": {}}
    for filename, urls in cfg["sources"].items():
        dest = raw_dir / filename
        source_url, digest = download_file_with_fallback(urls, dest, min_bytes=10_000)
        manifest["files"][filename] = {
            "path": str(dest),
            "size_bytes": dest.stat().st_size,
            "sha256": digest,
            "source": source_url,
        }

    manifest_path = raw_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def extract_zip_safe(zip_path: Path, extract_dir: Path) -> list[Path]:
    """Extract zip archive safely (preventing path traversal) and flatten nested dirs if needed."""
    extracted: list[Path] = []
    extract_dir_resolved = extract_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            member_name = Path(member.filename).name
            if not member_name or member_name.startswith("."):
                continue
            target = (extract_dir / member_name).resolve()
            if not str(target).startswith(str(extract_dir_resolved)):
                raise ValueError(f"Unsafe zip member path: {member.filename}")
            with zf.open(member) as src, target.open("wb") as dst:
                while chunk := src.read(1024 * 1024):
                    dst.write(chunk)
            extracted.append(target)
    return extracted


def download_cicids2017(config_path: str | Path = "configs/cicids2017.yaml") -> dict[str, Any]:
    """Download CICIDS2017 raw dataset (local CSVs, public Parquet mirror, or zip archive)."""
    cfg = load_yaml_config(config_path)["dataset"]
    raw_dir = resolve_project_path(cfg["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    expected_csv_names: list[str] = cfg.get("expected_csv_files", [])
    expected_csvs = [raw_dir / name for name in expected_csv_names]
    if expected_csvs and all(p.exists() and p.stat().st_size > 1_000_000 for p in expected_csvs):
        manifest = {
            "dataset": "cicids2017",
            "status": "already_present_csv",
            "files": {
                p.name: {"path": str(p), "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
                for p in expected_csvs
            },
        }
        (raw_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    expected_parquet_names: list[str] = cfg.get("expected_parquet_files", [])
    parquet_base_urls: list[str] = cfg.get("parquet_base_urls", [])
    if expected_parquet_names and parquet_base_urls:
        files_meta: dict[str, Any] = {}
        for name in expected_parquet_names:
            dest = raw_dir / name
            candidate_urls = [f"{base.rstrip('/')}/{name}" for base in parquet_base_urls]
            source_url, digest = download_file_with_fallback(
                candidate_urls, dest, timeout=300, min_bytes=1_000_000
            )
            files_meta[name] = {
                "path": str(dest),
                "size_bytes": dest.stat().st_size,
                "sha256": digest,
                "source": source_url,
            }
        manifest = {"dataset": "cicids2017", "status": "downloaded_parquet", "files": files_meta}
        (raw_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    archive_name = cfg["archive_name"]
    archive_path = raw_dir / archive_name
    urls = cfg["sources"][archive_name]
    source_url, archive_sha = download_file_with_fallback(
        urls, archive_path, timeout=180, min_bytes=1_000_000
    )
    extracted = extract_zip_safe(archive_path, raw_dir)

    manifest = {
        "dataset": "cicids2017",
        "archive": {
            "name": archive_name,
            "source": source_url,
            "sha256": archive_sha,
            "size_bytes": archive_path.stat().st_size,
        },
        "files": {
            p.name: {"path": str(p), "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in sorted(extracted)
        },
    }
    (raw_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
