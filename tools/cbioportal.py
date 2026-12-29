"""
cBioPortal TCGA Primary Tumor Data Module

Queries the TCGA PanCancer Atlas 2018 via the cBioPortal REST API to provide
primary tumor mRNA expression and somatic alteration data — complementing
cell-line-based sources (DepMap, LINCS) with primary patient tissue evidence.

API: https://www.cbioportal.org/api
Data: TCGA PanCancer Atlas 2018 (~10,000 primary tumor samples, 32 cancer types)
"""

import logging
import os

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

_BASE_URL = "https://www.cbioportal.org/api"
_TIMEOUT = 15
# molecular-data queries are split into this many parallel requests: one request
# for all 32 studies takes about 2 s, eight smaller ones about 0.5 s.
_CHUNKS = 8
_SSL_VERIFY = os.environ.get("CASCADE_SSL_NO_VERIFY", "0") != "1"

logger = logging.getLogger(__name__)

# Shared so connections are reused across calls and worker threads; not mutated
# after setup. Failed requests are retried once (the POSTs here only read data).
_session = requests.Session()
_session.mount("https://", HTTPAdapter(pool_maxsize=64, max_retries=Retry(
    total=1,
    backoff_factor=0.5,
    status_forcelist=(429, 502, 503, 504),
    allowed_methods=("GET", "POST"),
    respect_retry_after_header=False,
    raise_on_status=False,
)))

# TCGA PanCancer Atlas 2018 — 32 cancer types
# Keys: cBioPortal study prefix; Values: human-readable cancer type name
_TCGA_STUDIES = {
    "acc":      "Adrenocortical Carcinoma",
    "blca":     "Bladder Urothelial Carcinoma",
    "brca":     "Breast Invasive Carcinoma",
    "cesc":     "Cervical SCC & Adenocarcinoma",
    "chol":     "Cholangiocarcinoma",
    "coadread": "Colorectal Adenocarcinoma",
    "dlbc":     "Diffuse Large B-cell Lymphoma",
    "esca":     "Esophageal Carcinoma",
    "gbm":      "Glioblastoma Multiforme",
    "hnsc":     "Head and Neck SCC",
    "kich":     "Kidney Chromophobe",
    "kirc":     "Kidney Renal Clear Cell",
    "kirp":     "Kidney Renal Papillary Cell",
    "laml":     "Acute Myeloid Leukemia",
    "lgg":      "Brain Lower Grade Glioma",
    "lihc":     "Liver Hepatocellular Carcinoma",
    "luad":     "Lung Adenocarcinoma",
    "lusc":     "Lung Squamous Cell Carcinoma",
    "meso":     "Mesothelioma",
    "ov":       "Ovarian Serous Cystadenocarcinoma",
    "paad":     "Pancreatic Adenocarcinoma",
    "pcpg":     "Pheochromocytoma & Paraganglioma",
    "prad":     "Prostate Adenocarcinoma",
    "sarc":     "Sarcoma",
    "skcm":     "Skin Cutaneous Melanoma",
    "stad":     "Stomach Adenocarcinoma",
    "tgct":     "Testicular Germ Cell Tumors",
    "thca":     "Thyroid Carcinoma",
    "thym":     "Thymoma",
    "ucec":     "Uterine Corpus Endometrial",
    "ucs":      "Uterine Carcinosarcoma",
    "uvm":      "Uveal Melanoma",
}


_SUFFIX = "_tcga_pan_can_atlas_2018"
_DATA_SOURCE = "TCGA PanCancer Atlas 2018 (cBioPortal)"


def _get_entrez_id(gene_symbol: str) -> Optional[int]:
    """Resolve gene symbol to Entrez ID via cBioPortal API.

    Returns None if cBioPortal does not know the gene; raises
    requests.RequestException if the request fails.
    """
    resp = _session.get(f"{_BASE_URL}/genes/{gene_symbol}", timeout=_TIMEOUT, verify=_SSL_VERIFY)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.json().get("entrezGeneId")


def _post(path: str, body, projection: str = "SUMMARY") -> list:
    """POST to a multi-study fetch endpoint. Raises requests.RequestException on failure."""
    resp = _session.post(
        f"{_BASE_URL}/{path}",
        params={"projection": projection},
        json=body,
        timeout=_TIMEOUT,
        verify=_SSL_VERIFY,
    )
    resp.raise_for_status()
    return resp.json()


def _fetch_by_study(endpoint: str, profile: str, entrez_id: int, chunks: int = 1) -> dict:
    """Fetch one gene's records from a molecular profile in all TCGA studies.

    Studies are split across ``chunks`` parallel requests; any failure raises.
    Returns {cancer_prefix: [records]}; studies without records are absent.
    """
    studies = list(_TCGA_STUDIES)

    def fetch(group):
        return _post(f"{endpoint}/fetch", {
            "entrezGeneIds": [entrez_id],
            "molecularProfileIds": [f"{ct}{_SUFFIX}_{profile}" for ct in group],
        })

    by_study = {}
    with ThreadPoolExecutor(max_workers=chunks) as executor:
        for records in executor.map(fetch, [studies[i::chunks] for i in range(chunks)]):
            for d in records:
                ct = d["molecularProfileId"].split(_SUFFIX)[0]
                by_study.setdefault(ct, []).append(d)
    return by_study


def _fetch_sequenced_counts() -> dict:
    """Return {cancer_prefix: number of sequenced samples} for all TCGA studies."""
    lists = _post(
        "sample-lists/fetch",
        [f"{ct}{_SUFFIX}_sequenced" for ct in _TCGA_STUDIES],
        projection="DETAILED",
    )
    return {d["sampleListId"].split(_SUFFIX)[0]: d["sampleCount"] for d in lists}


def _error(gene_symbol: str, message: str) -> dict:
    return {"gene": gene_symbol, "error": message, "data_source": _DATA_SOURCE}


def _request_failed(gene_symbol: str, exc: Exception) -> dict:
    logger.warning("cBioPortal request failed for %s: %s", gene_symbol, exc)
    return _error(gene_symbol, f"cBioPortal request failed: {exc}")


def get_gene_tumor_expression(gene_symbol: str, top_n: int = 10) -> dict:
    """
    mRNA expression z-scores for a gene across TCGA PanCancer Atlas cancer types.

    Queries all 32 TCGA PanCancer Atlas studies concurrently and returns mean
    mRNA z-scores per cancer type, ranked from most to least overexpressed.

    Args:
        gene_symbol: Gene symbol (e.g., "MYC", "TP53")
        top_n: Number of top overexpressed / underexpressed cancer types to return

    Returns:
        Dict with:
        - gene: str
        - top_overexpressed: list[dict] (cancer_type, mean_z_score, num_samples)
        - top_underexpressed: list[dict]
        - num_cancer_types_queried: int
        - pan_cancer_mean_z: float
        - data_source: str
        - error: str (only on failure)
    """
    try:
        entrez_id = _get_entrez_id(gene_symbol)
        if entrez_id is None:
            return _error(gene_symbol, f"Gene '{gene_symbol}' not found in cBioPortal")
        by_study = _fetch_by_study(
            "molecular-data", "rna_seq_v2_mrna_median_Zscores", entrez_id, _CHUNKS)
    except requests.RequestException as e:
        return _request_failed(gene_symbol, e)

    cancer_stats = []
    all_values = []

    for ct, cancer_name in _TCGA_STUDIES.items():
        values = [d["value"] for d in by_study.get(ct, []) if d.get("value") is not None]
        if not values:
            continue
        cancer_stats.append({
            "cancer_type": cancer_name,
            "cancer_prefix": ct,
            "mean_z_score": round(sum(values) / len(values), 3),
            "num_samples": len(values),
        })
        all_values.extend(values)

    if not cancer_stats:
        return _error(gene_symbol, f"No expression data found for '{gene_symbol}' in TCGA PanCancer Atlas")

    cancer_stats.sort(key=lambda x: x["mean_z_score"], reverse=True)
    pan_cancer_mean_z = round(sum(all_values) / len(all_values), 3)

    return {
        "gene": gene_symbol,
        "top_overexpressed": cancer_stats[:top_n],
        "top_underexpressed": cancer_stats[-top_n:],
        "num_cancer_types_queried": len(cancer_stats),
        "pan_cancer_mean_z": pan_cancer_mean_z,
        "data_source": "TCGA PanCancer Atlas 2018 (cBioPortal)",
    }


def get_gene_alteration_frequency(gene_symbol: str) -> dict:
    """
    Somatic mutation and copy-number alteration (CNA) frequency across TCGA PanCancer Atlas.

    Queries mutation and GISTIC CNA data for all 32 TCGA PanCancer Atlas cancer types
    concurrently and returns pan-cancer and per-cancer alteration rates. If any
    request fails, returns an error rather than rates from partial data.

    Args:
        gene_symbol: Gene symbol (e.g., "MYC", "TP53")

    Returns:
        Dict with:
        - gene: str
        - mutation_frequency_pct: float    (pan-cancer % samples mutated)
        - amplification_frequency_pct: float  (pan-cancer % samples amplified)
        - deletion_frequency_pct: float    (pan-cancer % samples homozygous deleted)
        - most_altered_cancer_type: str
        - alteration_by_cancer: list[dict]  (cancer_type, mutation_pct, amplification_pct, deletion_pct)
        - data_source: str
        - error: str (only on failure)
    """
    try:
        entrez_id = _get_entrez_id(gene_symbol)
        if entrez_id is None:
            return _error(gene_symbol, f"Gene '{gene_symbol}' not found in cBioPortal")
        with ThreadPoolExecutor(max_workers=3) as executor:
            mut_future = executor.submit(_fetch_by_study, "mutations", "mutations", entrez_id)
            cna_future = executor.submit(_fetch_by_study, "molecular-data", "gistic", entrez_id, _CHUNKS)
            seq_future = executor.submit(_fetch_sequenced_counts)
            mutations = mut_future.result()
            cna = cna_future.result()
            sequenced = seq_future.result()
    except requests.RequestException as e:
        return _request_failed(gene_symbol, e)

    alteration_by_cancer = []
    total_mut = total_seq = total_amp = total_del = total_cna = 0

    for ct, cancer_name in _TCGA_STUDIES.items():
        cna_data = cna.get(ct, [])
        mut_count = len({m["sampleId"] for m in mutations.get(ct, []) if "sampleId" in m})
        mut_total = sequenced.get(ct, 0)
        # GISTIC: 2=amplification, 1=gain, 0=diploid, -1=hetloss, -2=homdel
        amp_count = sum(1 for d in cna_data if d.get("value") == 2)
        del_count = sum(1 for d in cna_data if d.get("value") == -2)
        cna_total = len(cna_data)

        if mut_total == 0 and cna_total == 0:
            continue

        mut_pct = round(100 * mut_count / mut_total, 2) if mut_total > 0 else 0.0
        amp_pct = round(100 * amp_count / cna_total, 2) if cna_total > 0 else 0.0
        del_pct = round(100 * del_count / cna_total, 2) if cna_total > 0 else 0.0

        alteration_by_cancer.append({
            "cancer_type": cancer_name,
            "cancer_prefix": ct,
            "mutation_pct": mut_pct,
            "amplification_pct": amp_pct,
            "deletion_pct": del_pct,
            "total_altered_pct": round(mut_pct + amp_pct + del_pct, 2),
        })

        total_mut += mut_count
        total_seq += mut_total
        total_amp += amp_count
        total_del += del_count
        total_cna += cna_total

    alteration_by_cancer.sort(key=lambda x: x["total_altered_pct"], reverse=True)
    most_altered = alteration_by_cancer[0]["cancer_type"] if alteration_by_cancer else None

    pan_mut_pct = round(100 * total_mut / total_seq, 2) if total_seq > 0 else 0.0
    pan_amp_pct = round(100 * total_amp / total_cna, 2) if total_cna > 0 else 0.0
    pan_del_pct = round(100 * total_del / total_cna, 2) if total_cna > 0 else 0.0

    return {
        "gene": gene_symbol,
        "mutation_frequency_pct": pan_mut_pct,
        "amplification_frequency_pct": pan_amp_pct,
        "deletion_frequency_pct": pan_del_pct,
        "most_altered_cancer_type": most_altered,
        "alteration_by_cancer": alteration_by_cancer,
        "data_source": "TCGA PanCancer Atlas 2018 (cBioPortal)",
    }


def get_cbioportal_stats() -> dict:
    """Return basic stats about TCGA PanCancer Atlas data via cBioPortal API."""
    try:
        resp = _session.get(f"{_BASE_URL}/info", timeout=_TIMEOUT, verify=_SSL_VERIFY)
        api_reachable = resp.status_code == 200
    except Exception:
        api_reachable = False

    return {
        "num_tcga_studies": len(_TCGA_STUDIES),
        "num_pan_cancer_samples_approx": 10967,
        "api_reachable": api_reachable,
        "data_source": "TCGA PanCancer Atlas 2018 (cBioPortal)",
    }
