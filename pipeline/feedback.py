"""User feedback (👍 / 👎) on answers.

Each rating is appended to a JSON-lines file (FEEDBACK_PATH), so it survives
restarts.

A user may change their mind (like, then dislike the same answer): every click
is kept in the file, but statistics use the latest rating per response.
A rating of ``cleared`` (the user un-clicked) removes the response from the
statistics.

The summary also compares human ratings with the LLM judge verdicts, which is a
direct measure of how far the judge can be trusted.
"""

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import logging
import threading
import uuid

from config import settings

logger = logging.getLogger(__name__)

RATINGS = ("up", "down", "cleared")


class FeedbackStore:
    def __init__(self, path: str = settings.FEEDBACK_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()

    def add(self, record: Dict[str, Any]) -> Dict[str, Any]:
        rating = record.get("rating")
        if rating not in RATINGS:
            raise ValueError(f"rating must be one of {', '.join(RATINGS)} (got {rating!r})")
        entry = {
            "feedback_id": uuid.uuid4().hex[:16],
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **{k: v for k, v in record.items() if v is not None},
        }
        line = json.dumps(entry, ensure_ascii=False, default=str)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return entry

    def load(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        records = []
        with self._lock, open(self.path, encoding="utf-8") as fh:
            for number, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    logger.warning(f"Skipping malformed feedback line {number} in {self.path}")
        return records

    @staticmethod
    def latest_per_response(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Latest rating for each response (records without response_id count individually)."""
        latest: Dict[str, Dict[str, Any]] = {}
        for i, record in enumerate(records):
            latest[record.get("response_id") or f"_{i}"] = record
        return [r for r in latest.values() if r.get("rating") in ("up", "down")]

    @staticmethod
    def summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
        rated = FeedbackStore.latest_per_response(records)
        up = sum(r["rating"] == "up" for r in rated)
        down = len(rated) - up

        by_model: Dict[str, Dict[str, int]] = {}
        for r in rated:
            key = f"{r.get('provider') or '?'}:{r.get('model') or '?'}"
            stats = by_model.setdefault(key, {"up": 0, "down": 0})
            stats[r["rating"]] += 1

        # Human vs LLM-judge agreement (only answers that were judged)
        compared = [r for r in rated if (r.get("judge") or {}).get("verdict") in ("pass", "fail")]
        agree = sum((r["judge"]["verdict"] == "pass") == (r["rating"] == "up") for r in compared)
        return {
            "ratings": len(rated),
            "up": up,
            "down": down,
            "satisfaction": round(up / len(rated), 3) if rated else None,
            "reasons": dict(Counter(r["reason"] for r in rated if r.get("reason")).most_common()),
            "by_model": by_model,
            "judge_agreement": {
                "compared": len(compared),
                "agreement_rate": round(agree / len(compared), 3) if compared else None,
                # judge said pass but the user disliked it: the judge is too lenient
                "judge_pass_user_down": sum(r["judge"]["verdict"] == "pass" and r["rating"] == "down" for r in compared),
                # judge said fail but the user liked it: the judge is too strict (or the user missed an error)
                "judge_fail_user_up": sum(r["judge"]["verdict"] == "fail" and r["rating"] == "up" for r in compared),
            },
            "clicks_logged": len(records),
        }

    def recent(self, limit: int = 50) -> Dict[str, Any]:
        records = self.load()
        return {"summary": self.summarize(records), "items": list(reversed(records))[:limit]}
