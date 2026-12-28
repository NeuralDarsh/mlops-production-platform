# MLOps Governance & Data Integrity: As-of temporal joins, TTL staleness checks, and look-ahead leakage auditing

import bisect
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

@dataclass
class FeatureRecord:
    """Represents a versioned historical feature snapshot for a single entity."""
    entity_id: str
    feature_ts: float
    values: Dict[str, Any]

@dataclass
class LabelEvent:
    """Represents a historical observation/label to be enriched with past features only."""
    event_id: str
    entity_id: str
    event_ts: float
    label: int

@dataclass
class JoinedTrainingRow:
    """Result of a point-in-time feature join paired with temporal audit metadata."""
    event_id: str
    entity_id: str
    event_ts: float
    label: int
    features: Dict[str, Any] = field(default_factory=dict)
    matched_feature_ts: Optional[float] = None
    feature_age_sec: Optional[float] = None
    status: str = "MATCHED"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "entity_id": self.entity_id,
            "event_ts": self.event_ts,
            "label": self.label,
            "matched_feature_ts": self.matched_feature_ts,
            "feature_age_sec": self.feature_age_sec,
            "status": self.status,
            "features": self.features
        }

class PointInTimeFeatureStore:
    """
    Performs causally valid point-in-time (as-of) joins between historical label events
    and feature snapshots, enforcing TTL freshness windows and auditing for data leakage.
    """
    def __init__(self, max_feature_age_sec: float = 3600.0):
        if max_feature_age_sec <= 0:
            raise ValueError("max_feature_age_sec must be strictly positive.")
        self.max_feature_age_sec = max_feature_age_sec
        self._store: Dict[str, Tuple[List[float], List[FeatureRecord]]] = {}

    def ingest_features(self, records: List[FeatureRecord]):
        """Indexes historical feature snapshots per entity sorted by feature_ts."""
        grouped: Dict[str, List[FeatureRecord]] = {}
        for rec in records:
            grouped.setdefault(rec.entity_id, []).append(rec)

        for entity_id, rec_list in grouped.items():
            existing_recs = self._store[entity_id][1] if entity_id in self._store else []
            combined = sorted(existing_recs + rec_list, key=lambda r: r.feature_ts)
            self._store[entity_id] = ([r.feature_ts for r in combined], combined)

    def _as_of_lookup(self, entity_id: str, event_ts: float) -> Optional[FeatureRecord]:
        """Finds the latest FeatureRecord with feature_ts <= event_ts via binary search."""
        entry = self._store.get(entity_id)
        if not entry:
            return None
        timestamps, records = entry
        idx = bisect.bisect_right(timestamps, event_ts) - 1
        if idx < 0:
            return None
        return records[idx]

    def build_training_dataset(
        self,
        label_events: List[LabelEvent],
        drop_stale: bool = False
    ) -> Dict[str, Any]:
        """Joins label events with point-in-time features and runs a leakage integrity audit."""
        rows: List[JoinedTrainingRow] = []
        matched_count = 0
        stale_count = 0
        missing_count = 0
        dropped_count = 0

        for evt in label_events:
            match = self._as_of_lookup(evt.entity_id, evt.event_ts)

            if match is None:
                missing_count += 1
                rows.append(JoinedTrainingRow(
                    event_id=evt.event_id,
                    entity_id=evt.entity_id,
                    event_ts=evt.event_ts,
                    label=evt.label,
                    status="MISSING_HISTORY"
                ))
                continue

            age_sec = round(evt.event_ts - match.feature_ts, 2)
            if age_sec > self.max_feature_age_sec:
                stale_count += 1
                if drop_stale:
                    dropped_count += 1
                    continue
                rows.append(JoinedTrainingRow(
                    event_id=evt.event_id,
                    entity_id=evt.entity_id,
                    event_ts=evt.event_ts,
                    label=evt.label,
                    features=dict(match.values),
                    matched_feature_ts=match.feature_ts,
                    feature_age_sec=age_sec,
                    status="STALE_EXCEEDED_TTL"
                ))
                continue

            matched_count += 1
            rows.append(JoinedTrainingRow(
                event_id=evt.event_id,
                entity_id=evt.entity_id,
                event_ts=evt.event_ts,
                label=evt.label,
                features=dict(match.values),
                matched_feature_ts=match.feature_ts,
                feature_age_sec=age_sec,
                status="MATCHED"
            ))

        leakage_audit = self.verify_no_future_leakage(rows)

        return {
            "summary": {
                "total_label_events": len(label_events),
                "output_rows": len(rows),
                "matched_fresh": matched_count,
                "stale_exceeded_ttl": stale_count,
                "missing_history": missing_count,
                "dropped_stale_rows": dropped_count,
                "max_feature_age_sec": self.max_feature_age_sec,
                **leakage_audit
            },
            "training_rows": [r.to_dict() for r in rows]
        }

    @staticmethod
    def verify_no_future_leakage(rows: List[JoinedTrainingRow]) -> Dict[str, Any]:
        """Audits every joined row to confirm matched_feature_ts <= event_ts."""
        violations = [
            row.event_id
            for row in rows
            if row.matched_feature_ts is not None and row.matched_feature_ts > row.event_ts
        ]
        return {
            "temporal_leakage_violations": len(violations),
            "leakage_audit_status": "PASS_CAUSALLY_VALID" if not violations else "FAIL_LEAKAGE_DETECTED",
            "violating_event_ids": violations
        }

if __name__ == "__main__":
    print("--- MLOps Governance: Point-in-Time Feature Join & Leakage Guard ---\n")

    store = PointInTimeFeatureStore(max_feature_age_sec=1800.0)  
    base_ts = 1766700000.0
    feature_history = [
        FeatureRecord("u_101", base_ts + 0, {"tx_count_1h": 2, "avg_amt": 45.0}),
        FeatureRecord("u_101", base_ts + 600, {"tx_count_1h": 5, "avg_amt": 120.5}),
        FeatureRecord("u_101", base_ts + 2400, {"tx_count_1h": 9, "avg_amt": 310.0}),  
        FeatureRecord("u_202", base_ts + 0, {"tx_count_1h": 1, "avg_amt": 19.0}),
    ]
    store.ingest_features(feature_history)

    label_events = [
        LabelEvent("evt_01", "u_101", base_ts + 300, label=0),    
        LabelEvent("evt_02", "u_101", base_ts + 900, label=1),   
        LabelEvent("evt_03", "u_202", base_ts + 3000, label=0),  
        LabelEvent("evt_04", "u_999", base_ts + 500, label=0),   
    ]
    print("Running point-in-time as-of join with 30-minute freshness TTL:")
    result = store.build_training_dataset(label_events, drop_stale=False)
    print("\nLeakage Audit & Training Dataset Report:")
    print(json.dumps(result, indent=2))