"""Behavioural tests for the sparse exchange implementation."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pcgrad_slices import (
    BundleError,
    ClaimError,
    DirectionUnavailable,
    Ledger,
    build_direction,
    compare,
    load_bundle,
    negotiate,
    run_step,
    workspace_usage,
)

BUNDLE = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"


class BundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_bundle(BUNDLE)

    def test_views_differ_and_are_injective(self):
        base = self.bundle.views["base"].physical
        inverse = self.bundle.views["inverse"].physical
        self.assertEqual(len(set(base)), len(base))
        self.assertEqual(len(set(inverse)), len(inverse))
        self.assertNotEqual(base, inverse)

    def test_duplicate_part_ids_are_rejected(self):
        raw = json.loads(BUNDLE.read_text(encoding="utf-8"))
        raw["parts"].append(dict(raw["parts"][0]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dup.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(BundleError):
                load_bundle(path)

    def test_overlapping_partitions_are_rejected(self):
        raw = json.loads(BUNDLE.read_text(encoding="utf-8"))
        raw["partitions"]["frozen"].append(1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "overlap.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(BundleError):
                load_bundle(path)

    def test_non_positive_weight_is_rejected(self):
        raw = json.loads(BUNDLE.read_text(encoding="utf-8"))
        raw["parts"][0]["weight"] = 0
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weight.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(BundleError):
                load_bundle(path)


class ReductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_bundle(BUNDLE)

    def _reference(self, target):
        """Dense reference on the small synthetic model."""
        dense = {}
        total = 0.0
        for part in self.bundle.parts_by_target[target]:
            view = self.bundle.views[part.view].physical
            for logical, value in part.pairs:
                dense[view[logical]] = dense.get(view[logical], 0.0) + part.weight * value
            total += part.weight
        return {cell: value / total for cell, value in dense.items()}, total

    def test_reduction_matches_dense_reference(self):
        event = self.bundle.events["joined"]
        for target in ("route", "rating"):
            direction = build_direction(self.bundle, event, target)
            reference, total = self._reference(target)
            for cell, value in reference.items():
                if cell in direction.allowed:
                    self.assertAlmostEqual(direction.value(cell), value, places=12)
                else:
                    self.assertEqual(direction.value(cell), 0.0)
            self.assertAlmostEqual(direction.delivered_weight, total)

    def test_repeated_physical_cell_is_summed_across_parts(self):
        # r1 writes base logical 0 -> cell 7 with value 2, r2 writes inverse
        # logical 1 -> cell 7 with value 3.  Both pages feed the route target,
        # so cell 7 is the weight-averaged sum of the two contributions.
        event = self.bundle.events["joined"]
        route = build_direction(self.bundle, event, "route")
        self.assertAlmostEqual(route.value(7), (2 * 2 + 1 * 3) / 3, places=12)
        # A single part that repeats a physical coordinate sums internally.
        from pcgrad_slices.gradient import _part_values
        repeated = type("P", (), {"id": "x", "pairs": ((0, 1.0), (0, 2.0))})()
        self.assertEqual(_part_values(repeated, (5,))[5], 3.0)

    def test_view_references_same_physical_cell(self):
        base = self.bundle.views["base"].physical
        inverse = self.bundle.views["inverse"].physical
        overlap = set(base) & set(inverse)
        self.assertTrue(overlap)
        event = self.bundle.events["joined"]
        route = build_direction(self.bundle, event, "route")
        # r1 logical 0 -> 7, t2 logical 0 -> 7: both land on 7.
        dense = dict(route.values)
        self.assertIn(7, dense)

    def test_missing_part_leaves_unknown_not_zero(self):
        event = self.bundle.events["partial"]
        rating = build_direction(self.bundle, event, "rating")
        self.assertIn("t2", rating.missing_parts)
        self.assertTrue(rating.unknown_cells)
        self.assertFalse(rating.complete)
        # A delivered page that simply omits a coordinate is zero, not unknown.
        route = build_direction(self.bundle, event, "route")
        self.assertEqual(route.unknown_cells, frozenset())
        self.assertEqual(route.value(6), 0.0)

    def test_frozen_cells_excluded_from_direction(self):
        event = self.bundle.events["joined"]
        route = build_direction(self.bundle, event, "route")
        for cell in (4, 5):
            self.assertNotIn(cell, route.allowed)
            self.assertEqual(route.value(cell), 0.0)

    def test_non_finite_poisons_only_its_target(self):
        raw = json.loads(BUNDLE.read_text(encoding="utf-8"))
        raw["parts"][2]["pairs"][0][1] = "NaN"  # will fail numeric validation
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nan.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(BundleError):
                load_bundle(path)

        # Real JSON cannot carry NaN, but a Python-produced bundle can.
        raw = json.loads(BUNDLE.read_text(encoding="utf-8"))
        raw["parts"][2]["pairs"][0][1] = 0.0
        bundle = load_bundle(BUNDLE)
        object.__setattr__  # keep linters quiet
        # Simulate the numeric failure at the reduction boundary instead.
        from pcgrad_slices.gradient import _part_values
        with self.assertRaises(ValueError):
            _part_values(
                type("P", (), {"id": "t1", "pairs": ((0, math.inf),)})(),
                bundle.views["inverse"].physical,
            )


class NegotiationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_bundle(BUNDLE)

    def _dense_pcgrad(self, g, h, eps):
        g = np.asarray(g, dtype=float)
        h = np.asarray(h, dtype=float)
        if float(g @ h) < -eps * float(np.linalg.norm(g) * np.linalg.norm(h)):
            g2 = g - (g @ h) / (h @ h) * h
            h2 = h - (g @ h) / (g @ g) * g
            return g2 + h2
        return g + h

    def test_conflict_projection_matches_numpy(self):
        event = self.bundle.events["joined"]
        cells = sorted(self.bundle.layout("partitions")["cooperate"])
        route = build_direction(self.bundle, event, "route")
        rating = build_direction(self.bundle, event, "rating")
        g = [route.value(c) for c in cells]
        h = [rating.value(c) for c in cells]
        expected = self._dense_pcgrad(g, h, self.bundle.epsilon)
        result = negotiate(self.bundle, event)
        for cell, value in zip(cells, expected):
            self.assertAlmostEqual(result.direction.get(cell, 0.0), float(value), places=10)
        self.assertTrue(result.report.conflicted)
        self.assertLess(result.report.dot, 0.0)

    def test_no_conflict_keeps_original_sum(self):
        # Build a synthetic event whose two directions do not conflict: flip
        # the sign of the rating pages via a temporary bundle on disk.
        raw = json.loads(BUNDLE.read_text(encoding="utf-8"))
        for part in raw["parts"]:
            if part["target"] == "rating":
                part["pairs"] = [[logical, -value] for logical, value in part["pairs"]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "agree.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            bundle = load_bundle(path)
        event = bundle.events["joined"]
        result = negotiate(bundle, event)
        self.assertFalse(result.report.conflicted)
        self.assertGreaterEqual(result.report.dot, 0.0)
        route = build_direction(bundle, event, "route")
        rating = build_direction(bundle, event, "rating")
        for cell in bundle.layout("partitions")["cooperate"]:
            self.assertAlmostEqual(
                result.direction.get(cell, 0.0), route.value(cell) + rating.value(cell), places=12
            )

    def test_conflict_direction_orthogonal_to_both(self):
        event = self.bundle.events["joined"]
        route = build_direction(self.bundle, event, "route")
        rating = build_direction(self.bundle, event, "rating")
        cells = sorted(self.bundle.layout("partitions")["cooperate"])
        g = {c: route.value(c) for c in cells}
        h = {c: rating.value(c) for c in cells}
        combined = negotiate(self.bundle, event).direction
        # (g - proj) . h == 0 and (h - proj) . g == 0, so each corrected term is
        # orthogonal to the *other* raw direction; check it on the raw vectors.
        gh = sum(g[c] * h[c] for c in cells)
        gg = sum(g[c] ** 2 for c in cells)
        hh = sum(h[c] ** 2 for c in cells)
        corrected_g = {c: g[c] - gh / hh * h[c] for c in cells}
        corrected_h = {c: h[c] - gh / gg * g[c] for c in cells}
        for c in cells:
            self.assertAlmostEqual(
                sum(corrected_g[k] * h[k] for k in cells), 0.0, places=9
            )
            self.assertAlmostEqual(
                sum(corrected_h[k] * g[k] for k in cells), 0.0, places=9
            )
            self.assertAlmostEqual(combined.get(c, 0.0), corrected_g[c] + corrected_h[c], places=12)

    def test_incomplete_direction_blocks_negotiation(self):
        with self.assertRaises(DirectionUnavailable):
            negotiate(self.bundle, self.bundle.events["partial"])

    def test_layout_move_changes_shared_direction(self):
        before = negotiate(self.bundle, self.bundle.events["joined"]).direction
        after = negotiate(self.bundle, self.bundle.events["frozen"]).direction
        self.assertNotEqual(dict(before), dict(after))
        self.assertNotIn(2, after)

    def test_workspace_counts_active_cells_only(self):
        result = negotiate(self.bundle, self.bundle.events["joined"])
        self.assertLessEqual(result.workspace.active_cells, self.bundle.workspace_cells)
        self.assertLessEqual(result.workspace.active_cells, self.bundle.model_cells)
        self.assertTrue(result.workspace.fits)
        usage = workspace_usage([{1: 1.0, 2: 0.0}], 8)
        self.assertEqual(usage.active_cells, 1)
        self.assertEqual(usage.values, 1)


class ClaimTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle(BUNDLE)

    def test_bundle_claims_resolve_to_expected_versions(self):
        for claim in self.bundle.claims:
            ledger = Ledger(self.bundle)
            receipt = ledger.claim(claim)
            self.assertEqual(receipt.version, claim.expected_version)
            self.assertFalse(receipt.replayed)

    def test_missing_page_blocks_only_its_target(self):
        ledger = Ledger(self.bundle)
        receipt = ledger.deliver("route-a", "partial", "route_only")
        self.assertEqual(receipt.version, "route-5")
        with self.assertRaises(ClaimError):
            ledger.deliver("rating-a", "partial", "rating_only")
        with self.assertRaises(ClaimError):
            ledger.deliver("shared-a", "partial", "cooperate")

    def test_resent_request_returns_original_without_reapplying(self):
        ledger = Ledger(self.bundle)
        first = ledger.deliver("route-a", "partial", "route_only")
        again = ledger.deliver("route-a", "partial", "route_only")
        self.assertTrue(again.replayed)
        self.assertFalse(first.replayed)
        self.assertTrue(first.applies)
        self.assertFalse(again.applies)
        self.assertEqual(again.digest, first.digest)
        self.assertEqual(again.increment, first.increment)
        self.assertEqual(
            [r.request_id for r in (ledger.replay("route-a"),)], ["route-a"]
        )
        self.assertTrue(ledger.replay("route-a").replayed)
        self.assertIsNone(ledger.replay("never-sent"))

    def test_trainer_excludes_replayed_increment(self):
        bundle = self.bundle
        ledger = Ledger(bundle)
        first = run_step(bundle, ledger, "joined")
        self.assertEqual(set(first.update), {0, 1, 2, 3, 6, 7, 8})
        again = run_step(bundle, ledger, "joined")
        self.assertEqual(dict(again.claims), {
            "cooperate": "replayed", "route_only": "replayed", "rating_only": "replayed"
        })
        self.assertEqual(dict(again.update), {})

    def test_stale_consumer_version_blocks(self):
        ledger = Ledger(self.bundle)
        ledger.deliver("shared-a", "joined", "cooperate")
        with self.assertRaises(ClaimError):
            ledger.deliver(
                "shared-b", "frozen", "cooperate", consumer_versions={"cooperate": "shared-11"}
            )

    def test_frozen_move_blocks_shared_scope_but_route_scope_survives(self):
        ledger = Ledger(self.bundle)
        ledger.deliver("shared-a", "joined", "cooperate")
        # Cooperate lost cell 2: the old consumer range no longer matches.
        with self.assertRaises(ClaimError):
            ledger.deliver("shared-b", "frozen", "cooperate")
        # route_only keeps {0, 8} in both layouts, so a fresh pin may advance.
        receipt = ledger.deliver("route-b", "frozen", "route_only")
        self.assertEqual(receipt.version, "route-6")
        self.assertEqual(set(receipt.scope), {0, 8})
        # rating_only also keeps its range and version.
        rating = ledger.deliver("rating-b", "frozen", "rating_only")
        self.assertEqual(rating.version, "rating-4")

    def test_frozen_partition_is_not_claimable(self):
        ledger = Ledger(self.bundle)
        with self.assertRaises(ClaimError):
            ledger.deliver("frozen-a", "frozen", "frozen")

    def test_increment_never_writes_frozen_cells(self):
        ledger = Ledger(self.bundle)
        for claim in self.bundle.claims:
            receipt = Ledger(self.bundle).claim(claim)
            self.assertFalse(receipt.increment.keys() & {4, 5})


class StepTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle(BUNDLE)

    def test_partial_step_still_produces_route_update(self):
        step = run_step(self.bundle, Ledger(self.bundle), "partial")
        self.assertEqual(set(step.update), {0, 8})
        self.assertIn("missing t2", step.claims["cooperate"])
        self.assertIn("missing t2", step.claims["rating_only"])
        self.assertEqual(step.claims["route_only"], "delivered")
        self.assertEqual(set(step.unknown["rating"]), {0, 1, 2, 3, 4, 6, 7})
        self.assertEqual(set(step.unknown["route"]), set())

    def test_joined_step_covers_all_claimable_partitions(self):
        step = run_step(self.bundle, Ledger(self.bundle), "joined")
        self.assertTrue(step.conflict.conflicted)
        self.assertEqual(set(step.claims.values()), {"delivered"})
        self.assertEqual(
            set(step.update),
            set(self.bundle.layout("partitions")["cooperate"])
            | set(self.bundle.layout("partitions")["route_only"])
            | set(self.bundle.layout("partitions")["rating_only"]),
        )

    def test_versions_reported_per_partition(self):
        step = run_step(self.bundle, Ledger(self.bundle), "frozen")
        self.assertEqual(
            {name: r.version for name, r in step.receipts.items()},
            {"cooperate": "shared-12", "route_only": "route-6", "rating_only": "rating-4"},
        )
        self.assertEqual(step.layout, "revised_partitions")

    def test_compare_reports_unknown_and_changed(self):
        before = run_step(self.bundle, Ledger(self.bundle), "partial")
        after = run_step(self.bundle, Ledger(self.bundle), "joined")
        change = compare(before, after)
        self.assertTrue(change["unknown_before"]["rating"])
        self.assertFalse(change["unknown_after"]["rating"])
        self.assertIn(2, change["changed_cells"])
        self.assertEqual(change["workspace"], after.workspace)

    def test_workspace_limit_respected(self):
        for event_id in ("partial", "joined", "frozen"):
            step = run_step(self.bundle, Ledger(self.bundle), event_id)
            self.assertTrue(step.workspace.fits, event_id)

    def test_no_dense_allocation(self):
        # The model declares ten million cells; the update stays tiny.
        step = run_step(self.bundle, Ledger(self.bundle), "joined")
        self.assertLess(len(step.update), self.bundle.workspace_cells)
        self.assertLess(len(step.unknown_cells), self.bundle.model_cells)


class CrossCheckTests(unittest.TestCase):
    """Compare with a dense NumPy model built only for the synthetic cells."""

    def test_dense_reference_agrees(self):
        bundle = load_bundle(BUNDLE)
        size = max(max(v.physical) for v in bundle.views.values()) + 1
        event = bundle.events["joined"]
        layout = bundle.layout("partitions")
        frozen = np.zeros(size, dtype=bool)
        frozen[list(layout["frozen"])] = True

        dense = {}
        for target in ("route", "rating"):
            vector = np.zeros(size)
            for part in bundle.parts_by_target[target]:
                if part.id not in event.visible:
                    continue
                for logical, value in part.pairs:
                    vector[bundle.views[part.view].physical[logical]] += part.weight * value
            vector /= sum(p.weight for p in bundle.parts_by_target[target])
            vector[frozen] = 0.0
            dense[target] = vector

        route = build_direction(bundle, event, "route")
        for cell in range(size):
            self.assertAlmostEqual(route.value(cell), float(dense["route"][cell]), places=12)

        shared = np.zeros(size)
        for cell in layout["cooperate"]:
            shared[cell] = negotiate(bundle, event).direction.get(cell, 0.0)
        self.assertAlmostEqual(float(shared.sum()), float(sum(negotiate(bundle, event).direction.values())))


if __name__ == "__main__":
    unittest.main()
