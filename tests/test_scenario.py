"""Scenario tests: the four things the brief asks to be demonstrated.

Run with ``python -m unittest discover -s tests -v``.
"""

from __future__ import annotations

import unittest

from mirror_store.engine import Cluster, SEEK, READ_BLOCK, DIFF_WALK
from mirror_store.scenario import (
    REGION_COLD,
    REGION_HOT,
    REGION_WIDE,
    block,
    build,
    payload,
)

RP = ["replica-a", "replica-b", "replica-c"]


def cluster(block_size: int = 64) -> Cluster:
    return Cluster(RP, rf=2, block_size=block_size)


class OfflineReplicaTests(unittest.TestCase):
    def test_returning_replica_is_not_used_for_reads_even_if_region_is_healthy(self):
        c = cluster()
        c.write(REGION_HOT, payload(8, seed=1))
        self.assertEqual(c.read(REGION_HOT).replica_set(), ["replica-a"])

        c.offline("replica-a")
        # The region still has RF=2 verified holders (b and c); nothing is
        # degraded, so a naive implementation would happily use a returning
        # replica.
        before = c.redundancy(REGION_HOT)
        self.assertTrue(before["protected"])

        c.online("replica-a")
        after_online = c.redundancy(REGION_HOT)
        self.assertTrue(after_online["protected"])
        self.assertNotIn("replica-a", after_online["trusted"])

        read = c.read(REGION_HOT)
        self.assertEqual(read.status, "ok")
        self.assertEqual(read.replica_set(), ["replica-b"])
        self.assertIn("replica-a", read.skipped_untrusted)

    def test_returning_replica_is_used_only_after_a_scrub_verifies_it(self):
        c = cluster()
        c.write(REGION_HOT, payload(8, seed=1))
        c.offline("replica-a")
        c.online("replica-a")
        self.assertNotIn("replica-a", c.redundancy(REGION_HOT)["trusted"])

        result = c.scrub_replica("replica-a")
        self.assertEqual(result.conflicts, [])
        self.assertIn("replica-a", c.redundancy(REGION_HOT)["trusted"])

        read = c.read(REGION_HOT)
        self.assertEqual(read.status, "ok")
        # After verification the returning copy is a legal read source again.
        self.assertEqual(read.replica_set(), ["replica-a"])
        self.assertNotIn("replica-a", read.skipped_untrusted)

    def test_offline_replica_missing_new_writes_is_caught_up_not_trusted(self):
        c = cluster()
        c.write(REGION_HOT, payload(8, seed=1))
        c.offline("replica-b")
        c.write(REGION_HOT, payload(8, seed=2))
        c.online("replica-b")
        # b has no copy of v2 at all; read must stay on a/c.
        self.assertEqual(c.read(REGION_HOT).replica_set(), ["replica-a"])
        result = c.scrub_replica("replica-b")
        self.assertEqual(result.repaired[0]["kind"], "catch-up")
        self.assertIn("replica-b", c.redundancy(REGION_HOT)["trusted"])


class TornAckTests(unittest.TestCase):
    def test_partial_blocks_after_ack_are_found_by_scrub_and_not_read(self):
        c = cluster()
        wr = c.write(
            REGION_HOT, payload(4, seed=1), lost_after_ack={"replica-c": [1, 3]}
        )
        self.assertEqual(wr.status, "committed")
        self.assertEqual(wr.lost_after_ack, ["replica-c"])
        # The write was acknowledged; the coordinator trusts a and b only.
        self.assertEqual(c.redundancy(REGION_HOT)["trusted"], ["replica-a", "replica-b"])

        read = c.read(REGION_HOT)
        self.assertEqual(read.status, "ok")
        self.assertNotIn("replica-c", read.replica_set())
        # Every block comes from a replica that actually has it.
        for b in read.plan:
            self.assertIn(b.replica, ("replica-a", "replica-b"))
            self.assertEqual(
                c.replicas[b.replica].block_payload(
                    REGION_HOT, c.region(REGION_HOT).current, b.index
                ),
                block(b.index, seed=1),
            )

        result = c.scrub_diff()
        self.assertEqual(result.findings[0]["kind"], "bad-blocks")
        self.assertEqual(sorted(result.findings[0]["blocks"]), [1, 3])
        self.assertEqual(result.repaired[0]["source"], "replica-a")
        self.assertIn("replica-c", c.redundancy(REGION_HOT)["trusted"])

    def test_readback_failure_is_not_acknowledged(self):
        c = cluster()
        wr = c.write(
            REGION_HOT, payload(4, seed=1), corrupt_readback={"replica-c": 0}
        )
        self.assertEqual(wr.failed_readback, ["replica-c"])
        self.assertNotIn("replica-c", wr.acked)
        self.assertNotIn("replica-c", c.region(REGION_HOT).trusted)
        self.assertTrue(c.read(REGION_HOT).status == "ok")

    def test_write_is_refused_below_rf(self):
        c = cluster()
        c.offline("replica-b")
        c.offline("replica-c")
        wr = c.write(REGION_HOT, payload(4, seed=1))
        self.assertEqual(wr.status, "failed")
        self.assertIsNone(c.region(REGION_HOT).current)


class SlowDuringVerificationTests(unittest.TestCase):
    def test_scrub_survives_a_peer_slowing_mid_verification(self):
        c = cluster()
        # 12 blocks so the verification pass is long enough for the slowdown
        # to land in the middle of it.
        c.write(REGION_HOT, payload(12, seed=1), lost_after_ack={"replica-c": [2]})
        c.slowdown("replica-c", after_blocks=4)  # 4 blocks into the verify pass
        result = c.scrub_diff()

        slow_events = [s for s in c.log if s.action == "slow"]
        self.assertTrue(slow_events, "slowdown should have fired mid-scrub")
        fired = slow_events[0]
        self.assertEqual(fired.replica, "replica-c")
        # It fired while the verify pass was still running, not before/after.
        verify = next(
            s for s in c.log if s.action == "scrub-verify" and s.region == REGION_HOT
        )
        self.assertLess(fired.at, verify.at)

        self.assertFalse(result.stopped_on_conflict)
        self.assertEqual(result.findings[0]["blocks"], [2])
        # The damaged block must be restored, not silently re-trusted.
        self.assertEqual(
            c.replicas["replica-c"].block_payload(
                REGION_HOT, c.region(REGION_HOT).current, 2
            ),
            block(2, seed=1),
        )
        self.assertIn("replica-c", c.redundancy(REGION_HOT)["trusted"])
        # The degradation is visible in the cost, not hidden.
        self.assertGreater(result.duration, 12 + 8 * 4)

    def test_read_avoids_a_slow_replica(self):
        c = cluster()
        c.write(REGION_HOT, payload(4, seed=1))
        c.slowdown("replica-a", immediately=True)
        read = c.read(REGION_HOT)
        self.assertEqual(read.status, "ok")
        self.assertNotIn("replica-a", read.replica_set())
        # every block served by a fast replica
        for b in read.plan:
            self.assertNotEqual(b.replica, "replica-a")


class ScanStrategyTests(unittest.TestCase):
    def test_diff_scan_reads_far_fewer_blocks_than_full_scan(self):
        full_cluster = build()
        diff_cluster = build()
        full = full_cluster.scrub_full()
        diff = diff_cluster.scrub_diff()
        self.assertGreater(full.blocks_read, diff.blocks_read)
        self.assertGreater(full.duration, diff.duration)
        # Same conclusion from both: the torn acked blocks on replica-c.
        self.assertEqual(full.findings, diff.findings)
        self.assertEqual(sorted(full.findings[0]["blocks"]), [1, 3])
        self.assertEqual(full.repaired, diff.repaired)

    def test_diff_scan_still_reads_regions_whose_digest_changed(self):
        c = build()
        c.inject_lost_blocks("replica-b", REGION_COLD, [0])
        result = c.scrub_diff()
        regions = {f["region"] for f in result.findings}
        self.assertIn(REGION_COLD, regions)
        # A region nobody touched is skipped, not read.
        self.assertGreater(result.regions_skipped, 0)
        self.assertNotIn(REGION_WIDE, regions)

    def test_diff_scan_matches_full_scan_recovery_times(self):
        full_cluster = build()
        diff_cluster = build()
        full_cluster.scrub_full()
        diff_cluster.scrub_diff()
        for region in (REGION_HOT, REGION_COLD, REGION_WIDE):
            self.assertEqual(
                full_cluster.region(region).recovered_at,
                diff_cluster.region(region).recovered_at,
                region,
            )


class RecoveryTimeTests(unittest.TestCase):
    def test_recovery_is_only_declared_when_rf_per_block_is_verified(self):
        c = cluster()
        c.write(REGION_HOT, payload(4, seed=1))
        c.inject_lost_blocks("replica-c", REGION_HOT, [0, 1])
        rep = c.redundancy(REGION_HOT)
        self.assertEqual(rep["holders"], 2)  # a and b still hold everything
        self.assertTrue(rep["protected"])

        c.offline("replica-b")
        rep = c.redundancy(REGION_HOT)
        self.assertEqual(rep["holders"], 1)
        self.assertFalse(rep["protected"])
        self.assertIsNone(c.region(REGION_HOT).recovered_at)

        c.online("replica-b")
        c.scrub_diff()
        self.assertIsNotNone(c.region(REGION_HOT).recovered_at)

    def test_recovery_time_reflects_repair_duration(self):
        c = cluster()
        c.write(REGION_WIDE, payload(20, seed=1))
        c.inject_lost_blocks("replica-c", REGION_WIDE, list(range(20)))
        c.offline("replica-b")  # only a's copy remains -> below RF
        self.assertFalse(c.redundancy(REGION_WIDE)["protected"])
        self.assertIsNone(c.region(REGION_WIDE).recovered_at)
        start = c.now
        c.online("replica-b")
        result = c.scrub_diff()
        recovered = c.region(REGION_WIDE).recovered_at
        self.assertIsNotNone(recovered)
        self.assertGreaterEqual(recovered, start)
        self.assertGreater(recovered - start, 20)  # a 20-block catch-up is not free
        self.assertEqual(result.finished_at, c.now)
        self.assertLessEqual(recovered, c.now)

    def test_read_plan_reports_which_block_came_from_which_replica(self):
        c = cluster()
        c.write(REGION_HOT, payload(4, seed=1))
        c.inject_lost_blocks("replica-a", REGION_HOT, [1])
        c.offline("replica-c")
        read = c.read(REGION_HOT)
        self.assertEqual(read.status, "ok")
        by_index = {b.index: b.replica for b in read.plan}
        self.assertEqual(by_index, {0: "replica-b", 1: "replica-b", 2: "replica-b", 3: "replica-b"})
        # a is still online but untrusted for this region now
        self.assertIn("replica-a", read.skipped_untrusted)


class ConflictTests(unittest.TestCase):
    def test_divergent_version_stops_scrub_and_blocks_reads(self):
        c = cluster()
        c.write(REGION_HOT, payload(4, seed=1))
        c.inject_divergent_version("replica-c", REGION_HOT, payload(4, seed=9))
        result = c.scrub_diff()
        self.assertTrue(result.stopped_on_conflict)
        self.assertEqual(result.conflicts[0]["region"], REGION_HOT)
        self.assertEqual(result.conflicts[0]["kind"], "unknown-version")
        self.assertTrue(c.region(REGION_HOT).conflicted)
        self.assertEqual(c.region(REGION_HOT).trusted, set())

        read = c.read(REGION_HOT)
        self.assertEqual(read.status, "unavailable")
        self.assertIn("conflicted", read.detail)

    def test_scrub_halts_the_whole_run_on_first_conflict(self):
        c = cluster()
        for region in (REGION_COLD, REGION_HOT, REGION_WIDE):
            c.write(region, payload(3, seed=1))
        c.inject_divergent_version("replica-b", REGION_COLD, payload(3, seed=8))
        # Damage a later region too; the scrub must not touch it.
        c.inject_lost_blocks("replica-c", REGION_WIDE, [0])
        result = c.scrub_diff()
        self.assertTrue(result.stopped_on_conflict)
        self.assertEqual([f["region"] for f in result.conflicts], [REGION_COLD])
        # It stopped at the conflict region; no repair was attempted afterwards.
        self.assertEqual(
            [r["region"] for r in result.repaired if r["region"] == REGION_WIDE], []
        )

    def test_writes_are_refused_while_conflicted_and_manual_resolve_clears_it(self):
        c = cluster()
        c.write(REGION_HOT, payload(4, seed=1))
        c.inject_divergent_version("replica-c", REGION_HOT, payload(4, seed=9))
        c.scrub_diff()
        with self.assertRaises(RuntimeError):
            c.write(REGION_HOT, payload(4, seed=2))

        wr = c.resolve_conflict_manual(REGION_HOT, payload(4, seed=3))
        self.assertEqual(wr.status, "committed")
        self.assertFalse(c.region(REGION_HOT).conflicted)
        self.assertTrue(c.read(REGION_HOT).status == "ok")
        # The divergent copy is gone from disk.
        for replica in c.replicas.values():
            for v in replica.versions_on_disk(REGION_HOT):
                self.assertIn(v, c.region(REGION_HOT).versions)

    def test_divergent_counter_among_known_versions_is_a_conflict(self):
        c = cluster()
        c.write(REGION_HOT, payload(4, seed=1))
        meta = c.region(REGION_HOT)
        # Fabricate a second writer that used the same counter, then teach the
        # coordinator about it as if it had been accepted elsewhere.
        from mirror_store.model import Version, VersionEntry, BlockRef
        rival = Version(meta.current.counter, "offline-writer")
        entry = meta.versions[meta.current]
        meta.versions[rival] = VersionEntry(
            rival, entry.digest, entry.blocks
        )
        result = c.scrub_diff()
        self.assertTrue(result.stopped_on_conflict)
        self.assertEqual(result.conflicts[0]["kind"], "divergent-counter")


if __name__ == "__main__":
    unittest.main()
