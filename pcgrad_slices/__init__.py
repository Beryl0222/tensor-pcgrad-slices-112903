"""Sparse multi-target gradient slices with partition-version delivery."""

from .bundle import Bundle, BundleError, Claim, Event, Part, View, load_bundle
from .gradient import (
    ConflictReport,
    ConflictResult,
    Direction,
    DirectionUnavailable,
    Workspace,
    build_direction,
    negotiate,
    require_complete,
    workspace_usage,
)
from .ledger import ClaimError, Ledger, Receipt
from .trainer import StepResult, compare, run_step

__all__ = [
    "Bundle",
    "BundleError",
    "Claim",
    "ClaimError",
    "ConflictReport",
    "ConflictResult",
    "Direction",
    "DirectionUnavailable",
    "Event",
    "Ledger",
    "Part",
    "Receipt",
    "StepResult",
    "View",
    "Workspace",
    "build_direction",
    "compare",
    "load_bundle",
    "negotiate",
    "require_complete",
    "run_step",
    "workspace_usage",
]
