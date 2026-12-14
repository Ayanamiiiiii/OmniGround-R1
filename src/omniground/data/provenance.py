"""Append-only sample-level provenance tracker (CuratorKIT-inspired).

Never silently drop dirty samples. Every filtering, deduplication, or verification
decision is recorded with structured reason codes and quantitative metrics so the
entire data cleaning funnel is 100% auditable and reproducible.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

DecisionType = Literal["kept", "rejected", "modified"]


@dataclass(frozen=True)
class ProvenanceRecord:
    """Single immutable audit event for one sample at one pipeline stage."""

    sample_id: str
    source: str
    stage: str
    decision: DecisionType
    reason_code: str = "OK"
    metrics: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class ProvenanceTracker:
    """Append-only JSONL writer and funnel statistics aggregator."""

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        sample_id: str,
        source: str,
        stage: str,
        decision: DecisionType,
        reason_code: str = "OK",
        metrics: dict[str, Any] | None = None,
    ) -> ProvenanceRecord:
        record = ProvenanceRecord(
            sample_id=sample_id,
            source=source,
            stage=stage,
            decision=decision,
            reason_code=reason_code,
            metrics=metrics or {},
        )
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(record.to_json() + "\n")
        return record

    def iter_records(self) -> list[ProvenanceRecord]:
        if not self.log_path.exists():
            return []
        records: list[ProvenanceRecord] = []
        with self.log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                records.append(ProvenanceRecord(**payload))
        return records

    def summarize_funnel(self) -> dict[str, Any]:
        """Compute stage-by-stage retention and rejection-reason breakdown."""
        records = self.iter_records()
        stage_decisions: dict[str, Counter[str]] = defaultdict(Counter)
        stage_reasons: dict[str, Counter[str]] = defaultdict(Counter)
        source_rejections: dict[str, Counter[str]] = defaultdict(Counter)

        for rec in records:
            stage_decisions[rec.stage][rec.decision] += 1
            if rec.decision == "rejected":
                stage_reasons[rec.stage][rec.reason_code] += 1
                source_rejections[rec.source][rec.reason_code] += 1

        stages_summary: dict[str, Any] = {}
        for stage, counts in stage_decisions.items():
            total = sum(counts.values())
            kept = counts.get("kept", 0) + counts.get("modified", 0)
            rejected = counts.get("rejected", 0)
            stages_summary[stage] = {
                "total": total,
                "kept": kept,
                "rejected": rejected,
                "retention_rate": round(kept / total, 4) if total > 0 else 0.0,
                "rejection_reasons": dict(stage_reasons[stage]),
            }

        return {
            "total_events": len(records),
            "stages": stages_summary,
            "rejections_by_source": {src: dict(cnt) for src, cnt in source_rejections.items()},
        }

    def export_report(self, report_path: str | Path) -> dict[str, Any]:
        report = self.summarize_funnel()
        out = Path(report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report
