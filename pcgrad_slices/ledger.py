"""Partition version claims and idempotent delivery.

Protocol rules encoded here
---------------------------
* The optimizer claims work *by partition version*.
* A missing page, or a page with a non-finite value, only blocks claims whose
  target depends on that page.  The other target may keep advancing its
  exclusive partition: its increment is written only inside that partition and
  therefore does not settle the shared promise.
* An exclusive claim is allowed only while the physical range used for the
  computation still matches the range the consumer holds for that partition,
  and while the claim does not change the parameter promise of an undelivered
  partition dependency.
* Moving a coordinate into the frozen region changes both the shared direction
  computation and the applicability of old receipts.  Whether *other*
  partitions remain claimable depends on physical range and version
  compatibility, not on the move alone.
* Resending an approved request looks up the original receipt; the gradient is
  never applied a second time.

Consumer model
--------------
``Ledger.delivered`` records the last successfully delivered receipt per
partition.  That is the consumer's version pin.  ``consumer_versions`` may be
passed when the caller holds an explicit parameter snapshot; the incoming
version must agree with it.  The physical scope is always checked against the
last delivery, because a moved coordinate changes what an old receipt covers.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping

from .bundle import Bundle, Claim, Event
from .gradient import DirectionUnavailable, build_direction, negotiate, require_complete

SHARED = "cooperate"
TARGET_OF_PARTITION = {SHARED: None, "route_only": "route", "rating_only": "rating"}
CLAIMABLE = tuple(TARGET_OF_PARTITION)


class ClaimError(RuntimeError):
    """A claim is rejected by the partition protocol."""


@dataclass(frozen=True, slots=True)
class Receipt:
    request_id: str
    event: str
    layout: str
    partition: str
    scope: frozenset[int]
    versions: str
    version: str
    increment: Mapping[int, float]
    replayed: bool = False

    @property
    def delivery(self) -> str:
        return f"{self.event}:{self.partition}:{self.version}"

    @property
    def digest(self) -> str:
        material = "|".join(
            [self.event, self.partition, self.versions, self.version,
             ",".join(str(c) for c in sorted(self.scope))]
        )
        return hashlib.sha256(material.encode("ascii")).hexdigest()[:16]

    @property
    def applies(self) -> bool:
        """A live receipt produces an update; a replayed one must not."""
        return not self.replayed


class Ledger:
    """Delivered versions plus the idempotency log of requests."""

    def __init__(self, bundle: Bundle) -> None:
        self.bundle = bundle
        self._delivered: dict[str, Receipt] = {}
        self._receipts: dict[str, Receipt] = {}

    # -- inspection ------------------------------------------------------
    def delivered(self, partition: str) -> Receipt | None:
        return self._delivered.get(partition)

    def receipt(self, request_id: str) -> Receipt | None:
        return self._receipts.get(request_id)

    def replay(self, request_id: str) -> Receipt | None:
        """Return the original receipt marked as a replay; never re-applies."""
        original = self._receipts.get(request_id)
        return None if original is None else replace(original, replayed=True)

    # -- claims ----------------------------------------------------------
    def claim(
        self,
        claim: Claim,
        *,
        consumer_versions: Mapping[str, str] | None = None,
    ) -> Receipt:
        return self.deliver(
            claim.id,
            claim.event,
            claim.partition,
            expected_version=claim.expected_version,
            consumer_versions=consumer_versions,
        )

    def deliver(
        self,
        request_id: str,
        event_id: str,
        partition: str,
        expected_version: str | None = None,
        consumer_versions: Mapping[str, str] | None = None,
    ) -> Receipt:
        existing = self._receipts.get(request_id)
        if existing is not None:
            return replace(existing, replayed=True)

        bundle = self.bundle
        if event_id not in bundle.events:
            raise ClaimError(f"unknown event {event_id!r}")
        event = bundle.events[event_id]
        if partition == "frozen":
            raise ClaimError("frozen region is not claimable")
        if partition not in CLAIMABLE:
            raise ClaimError(f"partition {partition!r} has no claim protocol")
        if partition not in bundle.layout(event.layout):
            raise ClaimError(f"unknown partition {partition!r}")

        table = bundle.version_tables[event.versions]
        version = table[partition]
        if expected_version is not None and version != expected_version:
            raise ClaimError(
                f"request {request_id!r}: requester expects {expected_version!r} "
                f"but event {event_id!r} delivers {version!r} for {partition!r}"
            )
        if consumer_versions is not None:
            pinned = consumer_versions.get(partition)
            if pinned is not None and pinned != version:
                raise ClaimError(
                    f"request {request_id!r}: consumer holds {pinned!r} for {partition!r}, "
                    f"event {event_id!r} computes on {version!r}"
                )

        scope = frozenset(bundle.layout(event.layout)[partition])
        if not scope:
            raise ClaimError(f"partition {partition!r} is empty in layout {event.layout!r}")

        state = self._delivered.get(partition)
        if state is not None and state.scope != scope:
            raise ClaimError(
                f"{partition!r}: physical range changed (held {len(state.scope)} cells, "
                f"event covers {len(scope)})"
            )

        increment = self._increment(event, partition, scope)

        receipt = Receipt(
            request_id=request_id,
            event=event.id,
            layout=event.layout,
            partition=partition,
            scope=scope,
            versions=event.versions,
            version=version,
            increment=increment,
        )
        self._delivered[partition] = receipt
        self._receipts[request_id] = receipt
        return receipt

    # -- internals -------------------------------------------------------
    def _increment(self, event: Event, partition: str, scope: frozenset[int]) -> Mapping[int, float]:
        target = TARGET_OF_PARTITION[partition]
        if target is None:
            try:
                shared = negotiate(self.bundle, event).direction
            except DirectionUnavailable as exc:
                raise ClaimError(f"{SHARED}: cannot negotiate shared direction: {exc}") from exc
            return MappingProxyType({cell: value for cell, value in shared.items() if cell in scope})

        direction = build_direction(self.bundle, event, target)
        try:
            require_complete(direction)
        except DirectionUnavailable as exc:
            raise ClaimError(f"{partition!r} depends on target {target!r}: {exc}") from exc
        return MappingProxyType(dict(direction.restrict(scope)))
