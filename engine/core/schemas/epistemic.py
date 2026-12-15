import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any


class EpistemicStatus(str, Enum):
    PROVEN = "PROVEN"
    COMPUTED = "COMPUTED"
    VIOLATION = "VIOLATION"
    NOT_MODELED = "NOT_MODELED"


@dataclass(frozen=True)
class Quantity:
    nominal: float
    unit: str
    tolerance_pct: float | None = None
    uncertainty_abs: float | None = None


@dataclass(frozen=True)
class AuditVerdict:
    check_id: str
    target: str
    status: EpistemicStatus
    summary: str
    provenance: dict[str, Any]


def canonical_sha256(payload: Any) -> str:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
