"""
Unit and integration tests for the ABAI Quality Control (QC) validation suite.
Verifies data integrity, predictions, circular statistics, meta-analysis, and cross-references.

Run with: .venv/bin/python3 -m pytest tests/test_abai_qc.py -v
"""

import os
import sys
import pytest

# Add src to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from abai_qc_check import ABAIQCValidator


@pytest.fixture(scope="module")
def qc_results():
    validator = ABAIQCValidator()
    return validator.run_all_checks()


class TestABAIQC:
    def test_overall_qc_status(self, qc_results):
        assert qc_results["qc_status"] == "PASSED", f"ABAI QC failed: {qc_results['failed_checks']} checks failed"
        assert qc_results["pass_rate_pct"] == 100.0

    def test_sample_accounting(self, qc_results):
        cat = qc_results["categories"]["Sample Accounting & Metadata"]
        for check in cat:
            assert check["status"] == "PASSED", f"Failed: {check['check']} - {check['message']}"

    def test_chronogauge_predictions(self, qc_results):
        cat = qc_results["categories"]["ChronoGauge Predictions & Model Uncertainty"]
        for check in cat:
            assert check["status"] == "PASSED", f"Failed: {check['check']} - {check['message']}"

    def test_circular_statistics(self, qc_results):
        cat = qc_results["categories"]["Circular Statistics & Per-Study Testing"]
        for check in cat:
            assert check["status"] == "PASSED", f"Failed: {check['check']} - {check['message']}"

    def test_meta_analysis(self, qc_results):
        cat = qc_results["categories"]["REML Random-Effects Meta-Analysis"]
        for check in cat:
            assert check["status"] == "PASSED", f"Failed: {check['check']} - {check['message']}"

    def test_transcriptional_enrichment(self, qc_results):
        cat = qc_results["categories"]["Transcriptional & GSEA Pathway Enrichment"]
        for check in cat:
            assert check["status"] == "PASSED", f"Failed: {check['check']} - {check['message']}"

    def test_xai_explainability(self, qc_results):
        cat = qc_results["categories"]["Explainable AI (XAI) & Reporter Gene Attribution"]
        for check in cat:
            assert check["status"] == "PASSED", f"Failed: {check['check']} - {check['message']}"

    def test_manuscript_concordance(self, qc_results):
        cat = qc_results["categories"]["Manuscript & Reporting Concordance"]
        for check in cat:
            assert check["status"] == "PASSED", f"Failed: {check['check']} - {check['message']}"
