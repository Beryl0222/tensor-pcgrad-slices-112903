"""Loading and validating the offline exchange bundle.

The bundle is plain JSON.  Validation here is deliberately structural: it only
rejects things the numeric layer could not interpret unambiguously (unknown
views, duplicate part identities, non-positive weights, duplicate physical
coordinates inside one partition table, ...).  Semantics such as "a missing
part means unknown" are handled by the reduction layer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

PARTITION_NAMES = ("cooperate", "route_only", "rating_only", "frozen")
TARGETS = ("route", "rating")


class BundleError(ValueError):
    """The bundle is malformed or internally inconsistent."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise BundleError(message)


def _as_int(value: object, where: str) -> int:
    _require(isinstance(value, int) and not isinstance(value, bool), f"{where}: expected int")
    return value


def _as_number(value: object, where: str) -> float:
    _require(isinstance(value, (int, float)) and not isinstance(value, bool), f"{where}: expected number")
    return float(value)


def _as_weight(value: object, where: str) -> float:
    weight = _as_number(value, where)
    _require(weight > 0.0, f"{where}: weight must be positive")
    return weight


@dataclass(frozen=True, slots=True)
class View:
    name: str
    physical: tuple[int, ...]

    def __len__(self) -> int:
        return len(self.physical)

    def __getitem__(self, logical: int) -> int:
        return self.physical[logical]


@dataclass(frozen=True, slots=True)
class Part:
    target: str
    id: str
    weight: float
    view: str
    pairs: tuple[tuple[int, float], ...]

    def entries(self) -> tuple[tuple[int, float], ...]:
        """Logical coordinates of this part outside its declared view."""
        return self.pairs


@dataclass(frozen=True, slots=True)
class Event:
    id: str
    visible: frozenset[str]
    versions: str
    layout: str = "partitions"


@dataclass(frozen=True, slots=True)
class Claim:
    id: str
    event: str
    partition: str
    expected_version: str
    expected_scope: frozenset[int] | None = None


@dataclass(frozen=True, slots=True)
class Bundle:
    parameter_id: str
    views: Mapping[str, View]
    layouts: Mapping[str, Mapping[str, tuple[int, ...]]]
    parts: tuple[Part, ...]
    parts_by_id: Mapping[str, Part]
    parts_by_target: Mapping[str, tuple[Part, ...]]
    events: Mapping[str, Event]
    version_tables: Mapping[str, Mapping[str, str]]
    claims: tuple[Claim, ...]
    epsilon: float
    workspace_cells: int
    model_cells: int

    # -- convenience ---------------------------------------------------
    def layout(self, name: str = "partitions") -> Mapping[str, tuple[int, ...]]:
        try:
            return self.layouts[name]
        except KeyError:
            raise BundleError(f"unknown partition table {name!r}") from None

    def version_of(self, values: str, partition: str) -> str | None:
        return self.version_tables.get(values, {}).get(partition)

    def scope(self, layout: str, partition: str) -> frozenset[int]:
        return frozenset(self.layout(layout)[partition])

    def union(self, layout: str) -> frozenset[int]:
        cells: set[int] = set()
        for cells_of in self.layout(layout).values():
            cells.update(cells_of)
        return frozenset(cells)


def _parse_view(name: str, data: object) -> View:
    _require(isinstance(data, list) and data, f"views.{name}: expected non-empty list")
    physical = tuple(_as_int(v, f"views.{name}") for v in data)
    _require(all(v >= 0 for v in physical), f"views.{name}: negative physical coordinate")
    _require(len(set(physical)) == len(physical), f"views.{name}: duplicate physical coordinate")
    return View(name, physical)


def _parse_layout(name: str, data: object) -> Mapping[str, tuple[int, ...]]:
    _require(isinstance(data, dict), f"{name}: expected object")
    _require(set(data) == set(PARTITION_NAMES), f"{name}: partitions must be {PARTITION_NAMES}")
    seen: dict[int, str] = {}
    table: dict[str, tuple[int, ...]] = {}
    for partition in PARTITION_NAMES:
        raw = data[partition]
        _require(isinstance(raw, list), f"{name}.{partition}: expected list")
        cells = tuple(_as_int(c, f"{name}.{partition}") for c in raw)
        for cell in cells:
            _require(cell >= 0, f"{name}.{partition}: negative physical coordinate {cell}")
            _require(cell not in seen, f"{name}: physical coordinate {cell} in both "
                                        f"{seen.get(cell)} and {partition}")
            seen[cell] = partition
        table[partition] = cells
    return MappingProxyType(table)


def _parse_part(data: object, views: Mapping[str, View], seen_ids: set[str]) -> Part:
    _require(isinstance(data, dict), "parts: expected object")
    target = data.get("target")
    _require(target in TARGETS, f"parts: unknown target {target!r}")
    part_id = data.get("id")
    _require(isinstance(part_id, str) and part_id, "parts: missing id")
    _require(part_id not in seen_ids, f"parts: duplicate id {part_id!r}")
    weight = _as_weight(data.get("weight"), f"parts.{part_id}.weight")
    view_name = data.get("view")
    _require(view_name in views, f"parts.{part_id}: unknown view {view_name!r}")
    raw_pairs = data.get("pairs")
    _require(isinstance(raw_pairs, list), f"parts.{part_id}: pairs must be a list")
    pairs: list[tuple[int, float]] = []
    for index, pair in enumerate(raw_pairs):
        _require(isinstance(pair, list) and len(pair) == 2, f"parts.{part_id}.pairs[{index}]: expected [logical, value]")
        logical = _as_int(pair[0], f"parts.{part_id}.pairs[{index}][0]")
        _require(0 <= logical < len(views[view_name]), f"parts.{part_id}.pairs[{index}]: logical index out of view")
        pairs.append((logical, _as_number(pair[1], f"parts.{part_id}.pairs[{index}][1]")))
    return Part(target, part_id, weight, view_name, tuple(pairs))


def _parse_event(data: object) -> Event:
    _require(isinstance(data, dict), "events: expected object")
    event_id = data.get("id")
    _require(isinstance(event_id, str) and event_id, "events: missing id")
    visible = data.get("visible")
    _require(isinstance(visible, list) and visible, f"events.{event_id}: visible must be non-empty")
    _require(all(isinstance(v, str) for v in visible), f"events.{event_id}: visible must be strings")
    _require(len(set(visible)) == len(visible), f"events.{event_id}: duplicate visible part")
    versions = data.get("values")
    _require(isinstance(versions, str), f"events.{event_id}: missing values table")
    layout = data.get("layout", "partitions")
    _require(isinstance(layout, str), f"events.{event_id}: layout must be a string")
    return Event(event_id, frozenset(visible), versions, layout)


def _parse_claim(data: object) -> Claim:
    _require(isinstance(data, dict), "claims: expected object")
    claim_id = data.get("id")
    _require(isinstance(claim_id, str) and claim_id, "claims: missing id")
    event = data.get("event")
    _require(isinstance(event, str), f"claims.{claim_id}: missing event")
    partition = data.get("partition")
    _require(partition in PARTITION_NAMES, f"claims.{claim_id}: unknown partition {partition!r}")
    expected = data.get("expected")
    _require(isinstance(expected, str), f"claims.{claim_id}: missing expected version")
    scope_raw = data.get("expected_scope")
    scope = None
    if scope_raw is not None:
        _require(isinstance(scope_raw, list), f"claims.{claim_id}: expected_scope must be a list")
        scope = frozenset(_as_int(c, f"claims.{claim_id}.scope") for c in scope_raw)
    return Claim(claim_id, event, partition, expected, scope)


def load_bundle(path: str | Path | None = "/workspace/inputs/exchange.json") -> Bundle:
    """Parse and validate an exchange bundle from ``path``."""
    source = Path(path) if path is not None else Path("/workspace/inputs/exchange.json")
    raw = json.loads(Path(source).read_text(encoding="utf-8"))
    _require(isinstance(raw, dict), "bundle: expected object")

    parameter_id = raw.get("parameter_id")
    _require(isinstance(parameter_id, str) and parameter_id, "bundle: missing parameter_id")

    raw_views = raw.get("views")
    _require(isinstance(raw_views, dict) and raw_views, "bundle: missing views")
    views = {name: _parse_view(name, data) for name, data in raw_views.items()}
    _require("base" in views, "bundle: missing base view")

    layouts: dict[str, Mapping[str, tuple[int, ...]]] = {
        "partitions": _parse_layout("partitions", raw.get("partitions")),
    }
    revised = raw.get("revised_partitions")
    if revised is not None:
        layouts["revised_partitions"] = _parse_layout("revised_partitions", revised)
    _require(raw.get("layout") is None, "bundle: top-level layout is not supported; use events")
    for layout_name, table in layouts.items():
        for partition in PARTITION_NAMES:
            if partition in table:
                for cell in table[partition]:
                    _require(cell in views["base"].physical or any(cell in v.physical for v in views.values()),
                             f"{layout_name}.{partition}: physical coordinate {cell} is not in any view")

    raw_parts = raw.get("parts")
    _require(isinstance(raw_parts, list), "bundle: parts must be a list")
    seen_ids: set[str] = set()
    parsed_parts: list[Part] = []
    for item in raw_parts:
        part = _parse_part(item, views, seen_ids)
        seen_ids.add(part.id)
        parsed_parts.append(part)
    parts = tuple(parsed_parts)
    parts_by_id = MappingProxyType({part.id: part for part in parts})
    parts_by_target = MappingProxyType(
        {target: tuple(p for p in parts if p.target == target) for target in TARGETS}
    )

    raw_events = raw.get("events")
    _require(isinstance(raw_events, list) and raw_events, "bundle: events must be a non-empty list")
    events_list = [_parse_event(item) for item in raw_events]
    events: dict[str, Event] = {}
    for event in events_list:
        _require(event.id not in events, f"events: duplicate id {event.id!r}")
        _require(event.layout in layouts, f"events.{event.id}: unknown layout {event.layout!r}")
        for part_id in event.visible:
            _require(part_id in parts_by_id, f"events.{event.id}: unknown part {part_id!r}")
        events[event.id] = event

    version_tables_raw = raw.get("parameter_versions", {})
    _require(isinstance(version_tables_raw, dict), "bundle: parameter_versions must be an object")
    version_tables: dict[str, Mapping[str, str]] = {}
    for name, table in version_tables_raw.items():
        _require(isinstance(table, dict), f"parameter_versions.{name}: expected object")
        _require(set(table) == set(PARTITION_NAMES), f"parameter_versions.{name}: partitions must be {PARTITION_NAMES}")
        for partition, version in table.items():
            _require(isinstance(version, str) and version, f"parameter_versions.{name}.{partition}: expected string")
        version_tables[name] = MappingProxyType(dict(table))
    for event in events.values():
        _require(event.versions in version_tables, f"events.{event.id}: unknown parameter_versions table "
                                                   f"{event.versions!r}")

    raw_claims = raw.get("claims", [])
    _require(isinstance(raw_claims, list), "bundle: claims must be a list")
    claims = tuple(_parse_claim(item) for item in raw_claims)
    claim_ids: set[str] = set()
    for claim in claims:
        _require(claim.id not in claim_ids, f"claims: duplicate id {claim.id!r}")
        claim_ids.add(claim.id)
        _require(claim.event in events, f"claims.{claim.id}: unknown event {claim.event!r}")
        event = events[claim.event]
        if claim.expected_scope is not None:
            _require(claim.expected_scope == frozenset(layouts[event.layout][claim.partition]),
                     f"claims.{claim.id}: expected_scope does not match event layout")

    limits = raw.get("limits", {})
    epsilon = _as_number(limits.get("epsilon", 1e-10), "limits.epsilon")
    _require(epsilon >= 0.0, "limits.epsilon must be non-negative")
    workspace_cells = _as_int(limits.get("workspace_cells", 64), "limits.workspace_cells")
    model_cells = _as_int(limits.get("model_cells", 10_000_001), "limits.model_cells")
    _require(workspace_cells > 0 and model_cells > 0, "limits must be positive")

    expected_targets = raw.get("expected", {})
    if expected_targets:
        _require(isinstance(expected_targets, dict), "bundle: expected must be an object")
        for target, ids in expected_targets.items():
            _require(target in TARGETS, f"expected: unknown target {target!r}")
            _require(isinstance(ids, list), f"expected.{target}: expected list")
            listed = {parts_by_id[i].target for i in ids if i in parts_by_id}
            _require(len(ids) == len(set(ids)), f"expected.{target}: duplicate part")
            _require(listed == {target}, f"expected.{target}: parts must belong to the target")

    return Bundle(
        parameter_id=parameter_id,
        views=MappingProxyType(views),
        layouts=MappingProxyType(layouts),
        parts=parts,
        parts_by_id=parts_by_id,
        parts_by_target=parts_by_target,
        events=MappingProxyType(events),
        version_tables=MappingProxyType(version_tables),
        claims=claims,
        epsilon=epsilon,
        workspace_cells=workspace_cells,
        model_cells=model_cells,
    )
