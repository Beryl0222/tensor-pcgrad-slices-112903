"""Training step: reduction, negotiation, partition claims and next update.

A single step:

1. reduces every visible page into a sparse physical direction per target;
2. negotiates the shared direction on the cooperate cells;
3. lets each target advance its exclusive partition when its own direction is
   complete, independently of the other target's missing pages;
4. reports still-unknown cells and the claims that were blocked or replayed.

The returned :class:`StepResult` exposes the directions before and after
negotiation, the partition versions actually delivered, the cells that remain
unknown, and the update the optimizer may apply now.  Everything it holds is
sparse; a ten-million-cell model is only a declared bound, never an allocation.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from .bundle import Bundle, Event
from .gradient import (
    ConflictReport,
    Direction,
    DirectionUnavailable,
    Workspace,
    build_direction,
    exclusive_slice,
    negotiate,
    workspace_usage,
)
from .ledger import ClaimError, Ledger, Receipt

TARGETS = ("route", "rating")
PARTITIONS = ("cooperate", "route_only", "rating_only")


@dataclass(frozen=True, slots=True)
class StepResult:
    event: str
    layout: str
    versions: str
    directions: Mapping[str, Direction]
    shared: Mapping[int, float]
    conflict: ConflictReport
    exclusive: Mapping[str, Mapping[int, float]]
    receipts: Mapping[str, Receipt]
    claims: Mapping[str, str]
    unknown: Mapping[str, frozenset[int]]
    update: Mapping[int, float]
    workspace: Workspace

    @property
    def before(self) -> Mapping[str, Mapping[int, float]]:
        """Per-target directions restricted to the cells the target may own."""
        return MappingProxyType({t: d.restrict(d.allowed) for t, d in self.directions.items()})

    @property
    def after(self) -> Mapping[int, float]:
        """The negotiated shared direction plus the delivered exclusive slices."""
        return self.update

    @property
    def unknown_cells(self) -> frozenset[int]:
        cells: set[int] = set()
        for target_cells in self.unknown.values():
            cells.update(target_cells)
        return frozenset(cells)

    def plan(self) -> Mapping[str, object]:
        """Everything the trainer needs to account for the step."""
        return MappingProxyType(
            {
                "event": self.event,
                "layout": self.layout,
                "versions": self.versions,
                "conflict": self.conflict,
                "receipts": self.receipts,
                "claims": self.claims,
                "unknown": self.unknown,
                "workspace": self.workspace,
            }
        )


def run_step(
    bundle: Bundle,
    ledger: Ledger,
    event_id: str,
    *,
    request_ids: Mapping[str, str] | None = None,
    consumer_versions: Mapping[str, str] | None = None,
    partitions: tuple[str, ...] = PARTITIONS,
) -> StepResult:
    """Execute one training step for ``event_id``.

    ``request_ids`` maps a partition name to a stable request identity.  A
    repeated identity returns the original receipt (``replayed=True``) and its
    increment is excluded from the update, so a gradient is never applied twice.
    """
    if event_id not in bundle.events:
        raise KeyError(event_id)
    event: Event = bundle.events[event_id]
    request_ids = dict(request_ids or {})

    directions: dict[str, Direction] = {}
    unknown: dict[str, frozenset[int]] = {}
    for target in TARGETS:
        direction = build_direction(bundle, event, target)
        directions[target] = direction
        unknown[target] = direction.unknown_cells

    claims: dict[str, str] = {}
    try:
        negotiated = negotiate(bundle, event)
        shared: Mapping[int, float] = negotiated.direction
        conflict = negotiated.report
    except DirectionUnavailable as exc:
        shared = MappingProxyType({})
        conflict = ConflictReport(dot=0.0, norm_a=0.0, norm_b=0.0, threshold=0.0, conflicted=False)
        if "cooperate" in partitions:
            claims["cooperate"] = f"blocked: {exc}"

    exclusive: dict[str, Mapping[int, float]] = {}
    for partition in ("route_only", "rating_only"):
        try:
            values, _ = exclusive_slice(bundle, event, partition)
        except DirectionUnavailable as exc:
            if partition in partitions:
                claims[partition] = f"blocked: {exc}"
            continue
        exclusive[partition] = values

    receipts: dict[str, Receipt] = {}
    for partition in partitions:
        if partition not in PARTITIONS:
            raise KeyError(partition)
        if partition in claims:
            continue
        request_id = request_ids.get(partition, f"{event_id}:{partition}")
        try:
            receipt = ledger.deliver(
                request_id,
                event_id,
                partition,
                consumer_versions=consumer_versions,
            )
        except ClaimError as exc:
            claims[partition] = f"blocked: {exc}"
            continue
        receipts[partition] = receipt
        claims[partition] = "replayed" if receipt.replayed else "delivered"

    update: dict[int, float] = {}
    for receipt in receipts.values():
        if not receipt.applies:
            continue
        for cell, value in receipt.increment.items():
            update[cell] = update.get(cell, 0.0) + value

    workspace = workspace_usage([shared, *exclusive.values(), update], bundle.workspace_cells)
    return StepResult(
        event=event.id,
        layout=event.layout,
        versions=event.versions,
        directions=MappingProxyType(directions),
        shared=shared,
        conflict=conflict,
        exclusive=MappingProxyType(exclusive),
        receipts=MappingProxyType(receipts),
        claims=MappingProxyType(claims),
        unknown=MappingProxyType(unknown),
        update=MappingProxyType({cell: value for cell, value in update.items() if value != 0.0}),
        workspace=workspace,
    )


def compare(left: StepResult, right: StepResult) -> Mapping[str, object]:
    """Summarise what changed between two steps for trainer review."""
    cells = set(left.update) | set(right.update)
    return MappingProxyType(
        {
            "changed_cells": frozenset(
                cell for cell in cells if left.update.get(cell, 0.0) != right.update.get(cell, 0.0)
            ),
            "unknown_before": left.unknown,
            "unknown_after": right.unknown,
            "claims_before": left.claims,
            "claims_after": right.claims,
            "conflict_before": left.conflict,
            "conflict_after": right.conflict,
            "workspace": right.workspace,
            "usable_update": right.update,
        }
    )
