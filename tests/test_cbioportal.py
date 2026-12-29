"""
Unit tests for tools/cbioportal.py — cBioPortal TCGA primary tumor data module.

All HTTP calls are mocked; no live API calls are made during testing.
"""

import pytest
import requests
from unittest.mock import patch, MagicMock

from tools.cbioportal import (
    _get_entrez_id,
    get_gene_tumor_expression,
    get_gene_alteration_frequency,
    get_cbioportal_stats,
    _fetch_by_study,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _mock_gene_resp(entrez_id=4609):
    """Return a mock requests.Response for the /genes/{symbol} endpoint."""
    mock = MagicMock()
    mock.status_code = 200
    mock.json.return_value = {"hugoGeneSymbol": "MYC", "entrezGeneId": entrez_id}
    mock.raise_for_status.return_value = None
    return mock


def _pid(ct, profile):
    return f"{ct}_tcga_pan_can_atlas_2018_{profile}"


def _fake_expression(values_by_study):
    """Stand-in for _fetch_by_study returning expression records."""
    def fetch(endpoint, profile, entrez_id, chunks=1):
        return {ct: [{"value": v} for v in values] for ct, values in values_by_study.items()}
    return fetch


def _fake_alterations(studies):
    """Stand-in for _fetch_by_study; studies = {ct: (mutated, amplified, deleted)} out of 100."""
    def fetch(endpoint, profile, entrez_id, chunks=1):
        if endpoint == "mutations":
            return {ct: [{"sampleId": f"S{i}"} for i in range(m)] for ct, (m, _, _) in studies.items()}
        return {ct: [{"value": 2}] * a + [{"value": -2}] * d + [{"value": 0}] * (100 - a - d)
                for ct, (_, a, d) in studies.items()}
    return fetch


def _mock_404():
    mock = MagicMock()
    mock.status_code = 404
    return mock


# ---------------------------------------------------------------------------
# _get_entrez_id
# ---------------------------------------------------------------------------

class TestGetEntrezId:
    @patch("tools.cbioportal._session.get")
    def test_returns_entrez_id(self, mock_get):
        mock_get.return_value = _mock_gene_resp(4609)
        result = _get_entrez_id("MYC")
        assert result == 4609
        mock_get.assert_called_once()

    @patch("tools.cbioportal._session.get")
    def test_returns_none_on_404(self, mock_get):
        mock_get.return_value = _mock_404()
        result = _get_entrez_id("NOTAREAL")
        assert result is None

    @patch("tools.cbioportal._session.get")
    def test_raises_on_connection_error(self, mock_get):
        mock_get.side_effect = requests.ConnectionError("unreachable")
        with pytest.raises(requests.ConnectionError):
            _get_entrez_id("MYC")


# ---------------------------------------------------------------------------
# _fetch_by_study
# ---------------------------------------------------------------------------

class TestFetchByStudy:
    @patch("tools.cbioportal._session.post")
    def test_chunks_cover_every_study_once(self, mock_post):
        mock_post.return_value.json.return_value = []
        _fetch_by_study("molecular-data", "gistic", 4609, chunks=8)
        sent = [p for c in mock_post.call_args_list for p in c.kwargs["json"]["molecularProfileIds"]]
        assert mock_post.call_count == 8
        assert len(sent) == len(set(sent)) == 32

    @patch("tools.cbioportal._session.post")
    def test_groups_records_by_study(self, mock_post):
        mock_post.return_value.json.return_value = [
            {"molecularProfileId": _pid("brca", "gistic"), "value": 2},
            {"molecularProfileId": _pid("coadread", "gistic"), "value": 0},
        ]
        result = _fetch_by_study("molecular-data", "gistic", 4609)
        assert sorted(result) == ["brca", "coadread"]
        assert len(mock_post.call_args.kwargs["json"]["molecularProfileIds"]) == 32


# ---------------------------------------------------------------------------
# get_gene_tumor_expression
# ---------------------------------------------------------------------------

@patch("tools.cbioportal._get_entrez_id", return_value=4609)
class TestGetGeneTumorExpression:
    @patch("tools.cbioportal._fetch_by_study")
    def test_returns_sorted_cancer_stats(self, mock_fetch, mock_entrez):
        mock_fetch.side_effect = _fake_expression({
            "brca": [1.5, 2.0, 0.8],
            "luad": [0.1, -0.2, 0.0],
            "gbm":  [3.0, 2.5, 2.8],
        })
        result = get_gene_tumor_expression("MYC", top_n=2)

        assert "error" not in result
        assert result["num_cancer_types_queried"] == 3
        assert [c["cancer_prefix"] for c in result["top_overexpressed"]] == ["gbm", "brca"]

    def test_returns_error_for_unknown_gene(self, mock_entrez):
        mock_entrez.return_value = None
        result = get_gene_tumor_expression("NOTAREAL")
        assert "not found" in result["error"]

    @patch("tools.cbioportal._fetch_by_study")
    def test_pan_cancer_mean(self, mock_fetch, mock_entrez):
        mock_fetch.side_effect = _fake_expression({"brca": [2.0, 2.5]})
        assert get_gene_tumor_expression("MYC")["pan_cancer_mean_z"] == pytest.approx(2.25)

    @patch("tools.cbioportal._fetch_by_study", return_value={})
    def test_returns_error_when_no_data(self, mock_fetch, mock_entrez):
        assert "No expression data" in get_gene_tumor_expression("MYC")["error"]

    @patch("tools.cbioportal._session.post", side_effect=requests.Timeout("timed out"))
    def test_reports_failed_request(self, mock_post, mock_entrez):
        assert "request failed" in get_gene_tumor_expression("MYC")["error"]


# ---------------------------------------------------------------------------
# get_gene_alteration_frequency
# ---------------------------------------------------------------------------

@patch("tools.cbioportal._get_entrez_id", return_value=4609)
class TestGetGeneAlterationFrequency:
    @patch("tools.cbioportal._fetch_sequenced_counts", return_value={"brca": 100})
    @patch("tools.cbioportal._fetch_by_study")
    def test_computes_pan_cancer_percentages(self, mock_fetch, mock_seq, mock_entrez):
        mock_fetch.side_effect = _fake_alterations({"brca": (40, 5, 1)})
        result = get_gene_alteration_frequency("TP53")

        assert "error" not in result
        assert result["mutation_frequency_pct"] == pytest.approx(40.0)
        assert result["amplification_frequency_pct"] == pytest.approx(5.0)
        assert result["deletion_frequency_pct"] == pytest.approx(1.0)
        assert result["most_altered_cancer_type"] == "Breast Invasive Carcinoma"

    def test_returns_error_for_unknown_gene(self, mock_entrez):
        mock_entrez.return_value = None
        assert "error" in get_gene_alteration_frequency("NOTAREAL")

    @patch("tools.cbioportal._fetch_sequenced_counts", return_value={"brca": 100, "luad": 100})
    @patch("tools.cbioportal._fetch_by_study")
    def test_alteration_by_cancer_sorted_descending(self, mock_fetch, mock_seq, mock_entrez):
        mock_fetch.side_effect = _fake_alterations({"luad": (5, 5, 0), "brca": (10, 30, 0)})
        by_cancer = get_gene_alteration_frequency("MYC")["alteration_by_cancer"]
        assert [e["cancer_prefix"] for e in by_cancer] == ["brca", "luad"]

    @patch("tools.cbioportal._fetch_sequenced_counts", side_effect=requests.HTTPError("503"))
    @patch("tools.cbioportal._fetch_by_study", return_value={})
    def test_reports_failure_instead_of_partial_rates(self, mock_fetch, mock_seq, mock_entrez):
        result = get_gene_alteration_frequency("MYC")
        assert "request failed" in result["error"]
        assert "mutation_frequency_pct" not in result


# ---------------------------------------------------------------------------
# get_cbioportal_stats
# ---------------------------------------------------------------------------

class TestGetCbioportalStats:
    @patch("tools.cbioportal._session.get")
    def test_api_reachable(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_get.return_value = mock_resp

        result = get_cbioportal_stats()
        assert result["api_reachable"] is True
        assert result["num_tcga_studies"] == 32

    @patch("tools.cbioportal._session.get")
    def test_api_unreachable(self, mock_get):
        mock_get.side_effect = requests.ConnectionError("unreachable")
        result = get_cbioportal_stats()
        assert result["api_reachable"] is False
        assert result["num_tcga_studies"] == 32
