"""The failure scenario from the brief, expressed as data and assertions.

Run ``python -m mirror_store.scenario`` to print the step log and the
comparison table.
"""

from __future__ import annotations

import sys
from typing import Dict

from .engine import Cluster

REGION_HOT = "region-hot"
REGION_COLD = "region-cold"
REGION_WIDE = "region-wide"


def block(i: int, size: int = 64, seed: int = 0) -> bytes:
    """Deterministic block content; ``seed``/``i`` make each block distinct."""
    tag = f"{seed:02d}:{i:04d}:".encode()
    return tag + bytes([(seed * 31 + i) % 251]) * (size - len(tag))


def payload(n: int, seed: int = 0, size: int = 64) -> bytes:
    return b"".join(block(i, size, seed) for i in range(n))


def build() -> Cluster:
    """Build the cluster with the *same* history for both scan strategies.

    Three replicas, RF=2.  Two small regions receive writes so that the
    coordinator has a verified digest for them; a third, wide region is large
    enough that the difference between "walk the diff log" and "read every
    block on every replica" is visible in virtual seconds.

    The hot region's second write is acknowledged by replica-c, but blocks
    1 and 3 are lost after the ack.  Nobody's read path notices; only a scrub
    that actually reads replica-c can.
    """
    cluster = Cluster(["replica-a", "replica-b", "replica-c"], rf=2, block_size=64)
    cluster.write(REGION_HOT, payload(4, seed=1))
    cluster.write(REGION_HOT, payload(4, seed=2),
                  lost_after_ack={"replica-c": [1, 3]})
    cluster.write(REGION_COLD, payload(2, seed=3))
    cluster.write(REGION_WIDE, payload(40, seed=4))
    return cluster


def run_full(cluster: Cluster):
    return cluster.scrub_full()


def run_diff(cluster: Cluster):
    return cluster.scrub_diff()


def compare() -> Dict[str, object]:
    full_cluster = build()
    diff_cluster = build()
    full = run_full(full_cluster)
    diff = run_diff(diff_cluster)
    return {"full": (full_cluster, full), "diff": (diff_cluster, diff)}


def main() -> int:
    comparison = compare()
    for name, (cluster, result) in comparison.items():
        print(f"=== {name} scrub ===")
        print("\n".join(cluster.log_lines()))
        print(
            f"summary: mode={result.mode} regions_scanned={result.regions_scanned} "
            f"regions_skipped={result.regions_skipped} "
            f"blocks_read={result.blocks_read} duration={result.duration}"
        )
        print("findings:", result.findings)
        print("repaired:", result.repaired)
        print("recovered_at:", {
            r: cluster.region(r).recovered_at for r in sorted(cluster.regions)
        })
        print()
    full_c, full_r = comparison["full"]
    diff_c, diff_r = comparison["diff"]
    print(
        f"full vs diff: blocks {full_r.blocks_read} -> {diff_r.blocks_read}; "
        f"time {full_r.duration} -> {diff_r.duration}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
