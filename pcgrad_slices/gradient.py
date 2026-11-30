"""Sparse CPU reduction, conflict projection and workspace accounting.

Gradients are sparse dictionaries keyed by *physical* coordinate.  Nothing in
this module allocates a dense vector over the model: the bundle declares a
model of ten million cells, and the protocol requires that unreferenced cells
never be materialised as explicit zeros.  A logical view maps a logical index
to a physical cell, and repeated references inside one part are summed.

Unknown versus zero
-------------------
* A logical coordinate inside a *delivered* page that the page does not mention
  is a structural zero.
* A whole page that was not delivered leaves every physical cell it could
  address *unknown*; that is not the same as zero.
* A delivered page whose real values are not finite poisons the direction of
  its target.

A direction is therefore only ``complete`` when every registered page of the
target arrived with finite values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping

from .bundle import Bundle, Event, Part, TARGETS

EXCLUSIVE_TARGET = {"route_only": "route", "rating_only": "rating"}


class DirectionUnavailable(RuntimeError):
    """A target direction cannot be used for the requested operation."""

    def __init__(self, target: str, reason: str, unknown: Iterable[int] = ()) -> None:
        super().__init__(f"{target}: {reason}")
        self.target = target
        self.reason = reason
        self.unknown = frozenset(unknown)


@dataclass(frozen=True, slots=True)
class Direction:
    target: str
    layout: str
    values: Mapping[int, float]
    allowed: frozenset[int]
    unknown_cells: frozenset[int]
    missing_parts: tuple[str, ...]
    invalid_parts: tuple[str, ...]
    delivered_weight: float

    @property
    def complete(self) -> bool:
        return not self.missing_parts and not self.invalid_parts and not self.unknown_cells

    def value(self, cell: int) -> float:
        return self.values.get(cell, 0.0)

    def restrict(self, cells: Iterable[int]) -> Mapping[int, float]:
        cells = frozenset(cells)
        return MappingProxyType({cell: v for cell, v in self.values.items() if cell in cells and v != 0.0})


@dataclass(frozen=True, slots=True)
class Workspace:
    active_cells: int
    values: int
    limit: int

    @property
    def fits(self) -> bool:
        return self.active_cells <= self.limit and self.values <= self.limit


@dataclass(frozen=True, slots=True)
class ConflictReport:
    dot: float
    norm_a: float
    norm_b: float
    threshold: float
    conflicted: bool


@dataclass(frozen=True, slots=True)
class ConflictResult:
    direction: Mapping[int, float]
    report: ConflictReport
    workspace: Workspace


def _check_finite(value: float, part: Part) -> None:
    if not math.isfinite(value):
        raise ValueError(part.id)


def _part_values(part: Part, view_physical: tuple[int, ...]) -> dict[int, float]:
    local: dict[int, float] = {}
    for logical, value in part.pairs:
        _check_finite(value, part)
        cell = view_physical[logical]
        local[cell] = local.get(cell, 0.0) + value
    return local


def _target_partition_cells(bundle: Bundle, layout: str, target: str) -> frozenset[int]:
    table = bundle.layout(layout)
    cells: set[int] = set()
    for partition, physical in table.items():
        if partition == "frozen":
            continue
        owner = EXCLUSIVE_TARGET.get(partition)
        if owner is not None and owner != target:
            continue
        # "cooperate" is shared by both targets.
        cells.update(physical)
    return frozenset(cells)


def build_direction(bundle: Bundle, event: Event, target: str) -> Direction:
    """Reduce one target's delivered pages into a sparse physical direction."""
    if target not in TARGETS:
        raise KeyError(target)
    registered = bundle.parts_by_target[target]
    visible = [part for part in registered if part.id in event.visible]
    missing = tuple(part.id for part in registered if part.id not in event.visible)

    values: dict[int, float] = {}
    invalid: list[str] = []
    delivered_weight = 0.0
    for part in visible:
        try:
            local = _part_values(part, bundle.views[part.view].physical)
        except ValueError:
            invalid.append(part.id)
            continue
        delivered_weight += part.weight
        for cell, value in local.items():
            values[cell] = values.get(cell, 0.0) + part.weight * value

    if delivered_weight <= 0.0:
        raise DirectionUnavailable(
            target, "no finite delivered pages", unknown=_registered_cells(bundle, registered)
        )
    for cell in tuple(values):
        values[cell] /= delivered_weight
        if values[cell] == 0.0:
            del values[cell]

    unknown: set[int] = set()
    for part in registered:
        if part.id in event.visible:
            continue
        unknown.update(bundle.views[part.view].physical)
    if invalid:
        for part in registered:
            if part.id in invalid:
                unknown.update(bundle.views[part.view].physical)

    allowed = _target_partition_cells(bundle, event.layout, target)
    registered_cells = _registered_cells(bundle, registered)
    allowed = frozenset(allowed & registered_cells)
    values = {cell: value for cell, value in values.items() if cell in allowed}

    return Direction(
        target=target,
        layout=event.layout,
        values=MappingProxyType(values),
        allowed=allowed,
        unknown_cells=frozenset(unknown),
        missing_parts=missing,
        invalid_parts=tuple(invalid),
        delivered_weight=delivered_weight,
    )


def _registered_cells(bundle: Bundle, parts: Iterable[Part]) -> frozenset[int]:
    cells: set[int] = set()
    for part in parts:
        cells.update(bundle.views[part.view].physical)
    return frozenset(cells)


def require_complete(direction: Direction) -> Direction:
    if direction.complete:
        return direction
    reason_bits: list[str] = []
    if direction.missing_parts:
        reason_bits.append("missing " + ",".join(direction.missing_parts))
    if direction.invalid_parts:
        reason_bits.append("non-finite " + ",".join(direction.invalid_parts))
    if direction.unknown_cells:
        reason_bits.append(f"{len(direction.unknown_cells)} unknown cells")
    raise DirectionUnavailable(direction.target, "; ".join(reason_bits), unknown=direction.unknown_cells)


def dot(a: Mapping[int, float], b: Mapping[int, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return math.fsum(a[cell] * b[cell] for cell in a if cell in b)


def norm_sq(vector: Mapping[int, float]) -> float:
    return math.fsum(value * value for value in vector.values())


def _projected_sum(
    g: Mapping[int, float], h: Mapping[int, float]
) -> dict[int, float]:
    """Remove each direction's projection onto the other, then add."""
    gg = norm_sq(g)
    hh = norm_sq(h)
    gh = dot(g, h)
    out: dict[int, float] = {}
    for cell in set(g) | set(h):
        gv = g.get(cell, 0.0)
        hv = h.get(cell, 0.0)
        corrected_g = gv - (gh / hh) * hv if hh > 0.0 else gv
        corrected_h = hv - (gh / gg) * gv if gg > 0.0 else hv
        total = corrected_g + corrected_h
        if total != 0.0:
            out[cell] = total
    return out


def negotiate(
    bundle: Bundle,
    event: Event,
    *,
    workspace_limit: int | None = None,
) -> ConflictResult:
    """PCGrad-style conflict resolution on the shared (cooperate) cells.

    Both target directions must be complete: a missing page means an unknown
    direction, and unknown directions are never treated as zero for the dot
    product.  The result lives on the cooperate cells, keyed by physical
    coordinate.
    """
    route = require_complete(build_direction(bundle, event, "route"))
    rating = require_complete(build_direction(bundle, event, "rating"))
    table = bundle.layout(event.layout)
    shared = frozenset(table["cooperate"])
    effective = shared & route.allowed & rating.allowed

    g = route.restrict(effective)
    h = rating.restrict(effective)
    norms_product = math.sqrt(norm_sq(g) * norm_sq(h))
    gh = dot(g, h)
    epsilon = bundle.epsilon
    threshold = epsilon * norms_product
    conflicted = gh < -threshold and math.sqrt(norm_sq(g)) > epsilon and math.sqrt(norm_sq(h)) > epsilon
    combined = _projected_sum(g, h) if conflicted else {
        cell: g.get(cell, 0.0) + h.get(cell, 0.0) for cell in set(g) | set(h)
    }
    combined = {cell: value for cell, value in combined.items() if value != 0.0}

    report = ConflictReport(
        dot=gh,
        norm_a=math.sqrt(norm_sq(g)),
        norm_b=math.sqrt(norm_sq(h)),
        threshold=threshold,
        conflicted=conflicted,
    )
    workspace = workspace_usage([g, h, combined], workspace_limit or bundle.workspace_cells)
    return ConflictResult(MappingProxyType(combined), report, workspace)


def workspace_usage(
    vectors: Iterable[Mapping[int, float]], limit: int
) -> Workspace:
    """Count active distinct cells plus scalar values held at once.

    Only active (non-zero) cells are counted; an idle slice of a ten-million
    cell model contributes nothing.
    """
    active: set[int] = set()
    scalar_values = 0
    for vector in vectors:
        active.update(cell for cell, value in vector.items() if value != 0.0)
        scalar_values += sum(1 for value in vector.values() if value != 0.0)
    return Workspace(len(active), scalar_values, limit)


def exclusive_slice(
    bundle: Bundle, event: Event, partition: str
) -> tuple[Mapping[int, float], Workspace]:
    """Average direction of the owning target restricted to its exclusive cells."""
    target = EXCLUSIVE_TARGET.get(partition)
    if target is None:
        raise KeyError(partition)
    direction = require_complete(build_direction(bundle, event, target))
    cells = bundle.layout(event.layout)[partition]
    values = direction.restrict(cells)
    return values, workspace_usage([values], bundle.workspace_cells)
