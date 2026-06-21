from __future__ import annotations

import gzip
import logging
import re
from pathlib import Path
from urllib.parse import urljoin

import requests


LOG = logging.getLogger(__name__)
NCBI_GEO = "https://ftp.ncbi.nlm.nih.gov/geo/"


def _geo_group(accession: str) -> str:
    match = re.match(r"([A-Z]+)(\d+)", accession.upper())
    if not match:
        raise ValueError(f"Unsupported GEO accession: {accession}")
    prefix, digits = match.groups()
    number = int(digits)
    if number < 1000:
        return f"{prefix}nnn"
    return f"{prefix}{number // 1000}nnn"


def series_matrix_dir(gse_id: str) -> str:
    gse_id = gse_id.upper()
    return urljoin(NCBI_GEO, f"series/{_geo_group(gse_id)}/{gse_id}/matrix/")


def platform_annot_url(gpl_id: str) -> str:
    gpl_id = gpl_id.upper()
    return urljoin(NCBI_GEO, f"platforms/{_geo_group(gpl_id)}/{gpl_id}/annot/{gpl_id}.annot.gz")


def list_series_matrix_urls(gse_id: str) -> list[str]:
    url = series_matrix_dir(gse_id)
    LOG.info("Listing GEO series matrix directory: %s", url)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    hrefs = re.findall(r'href="([^"]+_series_matrix\.txt\.gz)"', response.text)
    return [urljoin(url, href) for href in sorted(set(hrefs))]


def download_file(url: str, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        LOG.info("Using existing file: %s", out_path)
        return out_path
    LOG.info("Downloading %s -> %s", url, out_path)
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with out_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    return out_path


def read_text_maybe_gzip(path: str | Path) -> str:
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    return path.read_text(encoding="utf-8", errors="replace")
