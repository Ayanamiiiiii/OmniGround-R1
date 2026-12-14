"""Unit tests for append-only provenance tracking and funnel statistics."""

from pathlib import Path

from omniground.data.provenance import ProvenanceTracker


def test_provenance_tracker_logging_and_funnel_summary(tmp_path: Path) -> None:
    log_path = tmp_path / "provenance.jsonl"
    report_path = tmp_path / "funnel_report.json"

    tracker = ProvenanceTracker(log_path)
    tracker.log("s1", "docvqa", "L1_hygiene", "kept", "OK", {"laplacian_var": 120.5})
    tracker.log("s2", "docvqa", "L1_hygiene", "rejected", "LOW_LAPLACIAN_VARIANCE", {"laplacian_var": 12.1})
    tracker.log("s3", "chartqa", "L1_hygiene", "rejected", "PHASH_DUPLICATE", {"hamming": 2})

    report = tracker.export_report(report_path)
    assert report_path.exists()
    assert report["total_events"] == 3

    l1 = report["stages"]["L1_hygiene"]
    assert l1["total"] == 3
    assert l1["kept"] == 1
    assert l1["rejected"] == 2
    assert l1["retention_rate"] == round(1 / 3, 4)
    assert l1["rejection_reasons"] == {
        "LOW_LAPLACIAN_VARIANCE": 1,
        "PHASH_DUPLICATE": 1,
    }
