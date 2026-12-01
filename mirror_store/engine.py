"""Write/read/scrub engine for a locally mirrored block store.

Invariants the scenario tests pin down:

1. ``write`` acknowledges a replica only after an honest read-back + CRC of
   every block.  A replica that fails read-back is never trusted.
2. ``read`` serves only replicas in ``RegionMeta.trusted`` that are online and
   hold the current version.  Global byte availability is irrelevant: a
   replica returning from offline is untrusted until a scrub verifies it.
3. ``write`` records the digest a replica *should* have as ``verified[rid]``.
   A silent post-ack loss changes the actual digest but not ``verified``, so a
   diff scrub finds it without reading every region.
4. A scrub that meets a version the coordinator never accepted (divergent
   writer, same counter) marks the region conflicted and stops all automatic
   processing for the rest of the run.
5. ``recovered_at`` is the first moment the current version has ``rf`` verified
   holders for *every* block; it is the answer to "when is redundancy back".
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .model import (
    BLOCK_SIZE,
    BlockRef,
    RegionMeta,
    Replica,
    Version,
    VersionEntry,
    crc32,
    split_blocks,
)

# Virtual-second I/O cost model.  One unit is one block transferred.
SEEK = 2  # positioning cost once per (replica, region) visit
READ_BLOCK = 1  # reading one block
WRITE_BLOCK = 1  # writing one block during repair/catch-up
DIFF_WALK = 1  # fixed cost of consulting the diff log for one region


# ---------------------------------------------------------------------------
# result objects
# ---------------------------------------------------------------------------


@dataclass
class Step:
    at: int
    action: str
    region: Optional[str] = None
    version: Optional[str] = None
    replica: Optional[str] = None
    outcome: str = ""
    blocks: int = 0
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "at": self.at,
            "action": self.action,
            "region": self.region,
            "version": self.version,
            "replica": self.replica,
            "outcome": self.outcome,
            "blocks": self.blocks,
            "detail": self.detail,
        }

    def line(self) -> str:
        parts = [f"t={self.at:>5}", f"{self.action:<13}"]
        if self.region:
            parts.append(f"region={self.region}")
        if self.version:
            parts.append(f"version={self.version}")
        if self.replica:
            parts.append(f"replica={self.replica}")
        if self.blocks:
            parts.append(f"blocks={self.blocks}")
        parts.append(f"-> {self.outcome}")
        if self.detail:
            parts.append(f"({self.detail})")
        return " ".join(parts)


@dataclass
class WriteResult:
    region: str
    version: Optional[Version]
    status: str  # committed | failed
    acked: List[str] = field(default_factory=list)
    failed_readback: List[str] = field(default_factory=list)
    lost_after_ack: List[str] = field(default_factory=list)
    untrusted: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "region": self.region,
            "version": None if self.version is None else str(self.version),
            "status": self.status,
            "acked": list(self.acked),
            "failed_readback": list(self.failed_readback),
            "lost_after_ack": list(self.lost_after_ack),
            "untrusted": list(self.untrusted),
        }

    def line(self) -> str:
        return (
            f"write {self.region} {self.version}: {self.status} "
            f"acked={self.acked} failed_readback={self.failed_readback} "
            f"lost_after_ack={self.lost_after_ack} untrusted={self.untrusted}"
        )


@dataclass
class BlockPlan:
    index: int
    replica: str
    crc: int
    cost: int

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "replica": self.replica,
            "crc": self.crc,
            "cost": self.cost,
        }


@dataclass
class ReadResult:
    region: str
    version: Optional[Version]
    status: str  # ok | unavailable
    plan: List[BlockPlan] = field(default_factory=list)
    failed_blocks: List[int] = field(default_factory=list)
    skipped_untrusted: List[str] = field(default_factory=list)
    detail: str = ""

    def replica_set(self) -> List[str]:
        return sorted({b.replica for b in self.plan})

    def to_dict(self) -> dict:
        return {
            "region": self.region,
            "version": None if self.version is None else str(self.version),
            "status": self.status,
            "plan": [b.to_dict() for b in self.plan],
            "failed_blocks": list(self.failed_blocks),
            "skipped_untrusted": list(self.skipped_untrusted),
            "detail": self.detail,
        }

    def line(self) -> str:
        if self.status != "ok":
            return (
                f"read {self.region}: {self.status} "
                f"failed_blocks={self.failed_blocks} ({self.detail})"
            )
        blocks = ", ".join(f"b{b.index}->{b.replica}" for b in self.plan)
        return (
            f"read {self.region} {self.version}: [{blocks}] "
            f"replicas={','.join(self.replica_set())}"
        )


@dataclass
class ScrubResult:
    mode: str  # full | diff | replica
    replicas: List[str]
    regions_considered: int = 0
    regions_scanned: int = 0
    regions_skipped: int = 0
    blocks_read: int = 0
    duration: int = 0
    started_at: int = 0
    finished_at: int = 0
    findings: List[dict] = field(default_factory=list)
    repaired: List[dict] = field(default_factory=list)
    unrecoverable: List[dict] = field(default_factory=list)
    conflicts: List[dict] = field(default_factory=list)
    recovered: List[dict] = field(default_factory=list)
    stopped_on_conflict: bool = False
    stopped_reason: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "replicas": list(self.replicas),
            "regions_considered": self.regions_considered,
            "regions_scanned": self.regions_scanned,
            "regions_skipped": self.regions_skipped,
            "blocks_read": self.blocks_read,
            "duration": self.duration,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "findings": self.findings,
            "repaired": self.repaired,
            "unrecoverable": self.unrecoverable,
            "conflicts": self.conflicts,
            "recovered": self.recovered,
            "stopped_on_conflict": self.stopped_on_conflict,
            "stopped_reason": self.stopped_reason,
        }


# ---------------------------------------------------------------------------
# cluster
# ---------------------------------------------------------------------------


class Cluster:
    def __init__(
        self,
        replicas: Sequence[str],
        rf: int = 2,
        block_size: int = BLOCK_SIZE,
        slow_factor: int = 8,
    ) -> None:
        if rf < 1:
            raise ValueError("rf must be >= 1")
        if rf > len(replicas):
            raise ValueError("rf cannot exceed replica count")
        self.rf = rf
        self.block_size = block_size
        self.slow_factor = slow_factor
        self.replicas: Dict[str, Replica] = {r: Replica(r) for r in replicas}
        self.regions: Dict[str, RegionMeta] = {}
        self.log: List[Step] = []
        self.now = 0

    # -- small helpers ---------------------------------------------------
    def _record(self, action: str, outcome: str = "", **kw) -> None:
        self.log.append(Step(at=self.now, action=action, outcome=outcome, **kw))

    def region(self, region_id: str) -> RegionMeta:
        meta = self.regions.get(region_id)
        if meta is None:
            meta = RegionMeta(region_id)
            self.regions[region_id] = meta
        return meta

    @staticmethod
    def _key(region: str, version: Version, index: int) -> str:
        return f"{region}/{version}/{index}"

    def _cost(self, replica: Replica, units: int) -> int:
        return units * (self.slow_factor if replica.slow else 1)

    def _tick(self, replica: Replica, region: Optional[str] = None) -> None:
        """Count one block of replica I/O and apply a pending slowdown.

        The slowdown is triggered by cumulative replica I/O, not by wall time,
        so it can strike in the middle of a verification pass no matter which
        operation (read during verify, write during repair) is in flight.
        """
        replica.blocks_read += 1
        if (
            replica.slow_after_blocks is not None
            and not replica.slow
            and replica.blocks_read >= replica.slow_after_blocks
        ):
            replica.slow = True
            self._record(
                "slow",
                "degraded",
                region=region,
                replica=replica.replica_id,
                detail=f"after {replica.blocks_read} blocks",
            )

    def _read_block(
        self,
        replica: Replica,
        region: str,
        version: Version,
        index: int,
    ) -> Tuple[Optional[bytes], int]:
        self._tick(replica, region)
        cost = self._cost(replica, READ_BLOCK)
        self.now += cost
        return replica.block_payload(region, version, index), cost

    @staticmethod
    def _crc_ok(payload: Optional[bytes], crc: int) -> bool:
        return payload is not None and crc32(payload) == crc

    # -- redundancy ------------------------------------------------------
    def _holders(self, region: str, index: int) -> List[str]:
        meta = self.region(region)
        entry = meta.entry()
        if entry is None:
            return []
        replicas = {ref.replica for ref in entry.refs_for(index)}
        return [
            rid
            for rid in sorted(replicas)
            if rid in meta.trusted and self.replicas[rid].online
        ]

    def redundancy(self, region: str) -> dict:
        meta = self.region(region)
        entry = meta.entry()
        out = {
            "region": region,
            "version": None if meta.current is None else str(meta.current),
            "conflicted": meta.conflicted,
            "needed": self.rf,
            "per_block": {},
            "protected": False,
            "weakest_block": None,
            "holders": 0,
            "trusted": sorted(meta.trusted),
            "recovered_at": meta.recovered_at,
        }
        if entry is None or meta.current is None:
            return out
        weakest = None
        for index in sorted({ref.index for ref in entry.blocks}):
            holders = self._holders(region, index)
            out["per_block"][index] = holders
            if weakest is None or len(holders) < len(out["per_block"][weakest]):
                weakest = index
        if weakest is not None:
            out["weakest_block"] = weakest
            out["holders"] = len(out["per_block"][weakest])
            out["protected"] = (
                out["holders"] >= self.rf and not meta.conflicted
            )
        return out

    def _refresh_recovery(self, region: str) -> Optional[int]:
        """Record when redundancy became true; return that time or None."""
        meta = self.region(region)
        if self.redundancy(region)["protected"]:
            if meta.recovered_at is None:
                meta.recovered_at = self.now
                self._record("redundant", "restored", region=region)
            return meta.recovered_at
        meta.recovered_at = None
        return None

    # -- writes ----------------------------------------------------------
    def write(
        self,
        region: str,
        data: bytes,
        targets: Optional[Sequence[str]] = None,
        writer: str = "client",
        lost_after_ack: Optional[Dict[str, Sequence[int]]] = None,
        corrupt_readback: Optional[Dict[str, int]] = None,
    ) -> WriteResult:
        """Write ``data``; acknowledge only replicas that pass read-back.

        ``lost_after_ack`` simulates blocks that disappear *after* the ack and
        read-back: the coordinator's ``verified`` digest keeps the pre-loss
        snapshot, so only a later scrub can detect the loss.

        ``corrupt_readback`` simulates a replica that fails the immediate
        CRC check; it is not acknowledged and gains no trust.
        """
        meta = self.region(region)
        if meta.conflicted:
            raise RuntimeError(
                f"region {region} is conflicted; resolve manually before writing"
            )
        counter = max((v.counter for v in meta.versions), default=0) + 1
        version = Version(counter, writer)
        blocks = split_blocks(data, self.block_size)
        crcs = [crc32(b) for b in blocks]
        targets = list(targets) if targets is not None else list(self.replicas)
        self._record(
            "write-begin",
            "ok",
            region=region,
            version=str(version),
            blocks=len(blocks),
            detail=f"targets={','.join(targets)}",
        )

        per_replica: Dict[str, Tuple[BlockRef, ...]] = {}
        acked: List[str] = []
        failed_readback: List[str] = []
        lost: List[str] = []

        for rid in targets:
            replica = self.replicas[rid]
            if not replica.online:
                continue
            refs: List[BlockRef] = []
            for index, payload in enumerate(blocks):
                key = self._key(region, version, index)
                replica.put_block(region, version, index, key, payload)
                refs.append(
                    BlockRef(index, rid, key, crcs[index], len(payload))
                )
            per_replica[rid] = tuple(refs)

            if rid in (corrupt_readback or {}):
                bad = corrupt_readback[rid]
                key = self._key(region, version, bad)
                raw = bytearray(replica.storage[key])
                raw[0] ^= 0xFF
                replica.storage[key] = bytes(raw)

            ok = True
            for index in range(len(blocks)):
                payload, _ = self._read_block(replica, region, version, index)
                if not self._crc_ok(payload, crcs[index]):
                    ok = False
            if not ok:
                failed_readback.append(rid)
                self._record(
                    "write-nack",
                    "readback-failed",
                    region=region,
                    version=str(version),
                    replica=rid,
                    blocks=len(blocks),
                )
                continue

            acked.append(rid)
            # Snapshot what the replica *should* have at this instant.  Any
            # later silent loss must show up as a digest mismatch.
            intended = replica.region_digest(region)
            meta.verified[rid] = intended
            to_drop = sorted(set((lost_after_ack or {}).get(rid, ())))
            if to_drop:
                # Applied *after* the snapshot on purpose: the ack and the
                # read-back both succeeded, only a scrub can notice this.
                for index in to_drop:
                    replica.drop_block(region, version, index)
                lost.append(rid)
                self._record(
                    "write-ack",
                    "acked-then-lost",
                    region=region,
                    version=str(version),
                    replica=rid,
                    blocks=len(blocks),
                    detail=f"blocks vanished after ack: {to_drop}",
                )
            else:
                self._record(
                    "write-ack",
                    "ok",
                    region=region,
                    version=str(version),
                    replica=rid,
                    blocks=len(blocks),
                )

        if len(acked) < self.rf:
            self._record(
                "commit", "failed", region=region, version=str(version),
                detail=f"acks={len(acked)} < rf={self.rf}",
            )
            self._refresh_recovery(region)
            return WriteResult(
                region, None, "failed",
                acked=acked,
                failed_readback=failed_readback,
                lost_after_ack=lost,
                untrusted=sorted(set(targets) - set(acked)),
            )

        merged: List[BlockRef] = []
        for rid in acked:
            merged.extend(per_replica[rid])
        entry = VersionEntry(
            version=version,
            digest=hashlib.sha256(data).hexdigest()[:16],
            blocks=tuple(merged),
        )
        meta.versions[version] = entry
        meta.current = version
        meta.trusted = set(acked) - set(lost)
        # A new current version must re-earn its redundancy figure.
        meta.recovered_at = None
        self._record(
            "commit",
            "committed",
            region=region,
            version=str(version),
            detail=f"trusted={','.join(sorted(meta.trusted)) or '-'}",
        )
        self._refresh_recovery(region)
        return WriteResult(
            region, version, "committed",
            acked=acked,
            failed_readback=failed_readback,
            lost_after_ack=lost,
            untrusted=sorted(set(targets) - set(meta.trusted)),
        )

    # -- reads -----------------------------------------------------------
    def read(self, region: str, fail_replica: Optional[str] = None) -> ReadResult:
        meta = self.region(region)
        entry = meta.entry()
        if meta.conflicted:
            return ReadResult(
                region, meta.current, "unavailable",
                detail="region conflicted; automatic reads refused",
            )
        if entry is None or meta.current is None:
            return ReadResult(region, None, "unavailable", detail="no current version")

        skipped = sorted(
            rid
            for rid in self.replicas
            if (not self.replicas[rid].online) or rid not in meta.trusted
        )
        plan: List[BlockPlan] = []
        failed: List[int] = []
        for index in sorted({ref.index for ref in entry.blocks}):
            block_crc = next(r.crc for r in entry.refs_for(index))
            holders = self._holders(region, index)
            holders = [h for h in holders if h != fail_replica]
            if not holders:
                failed.append(index)
                continue
            # Prefer the cheapest trusted holder; a slow replica is avoided
            # while a healthy peer is available.
            holders.sort(
                key=lambda h: (
                    self.slow_factor if self.replicas[h].slow else 1,
                    h,
                )
            )
            chosen = None
            last_cost = 0
            for rid in holders:
                payload, cost = self._read_block(
                    self.replicas[rid], region, meta.current, index
                )
                last_cost = cost
                if self._crc_ok(payload, block_crc):
                    chosen = rid
                    break
            if chosen is None:
                failed.append(index)
                continue
            plan.append(BlockPlan(index, chosen, block_crc, last_cost))

        status = "unavailable" if failed else "ok"
        result = ReadResult(
            region, meta.current, status, plan=plan,
            failed_blocks=failed, skipped_untrusted=skipped,
            detail="" if not failed else "no trusted holder for block(s)",
        )
        self._record(
            "read",
            status,
            region=region,
            version=str(meta.current),
            blocks=len(plan),
            detail=result.line(),
        )
        return result

    # -- scrubbing entry points ------------------------------------------
    def scrub_full(self, replicas: Optional[Sequence[str]] = None) -> ScrubResult:
        return self._scrub(replicas, mode="full")

    def scrub_diff(self, replicas: Optional[Sequence[str]] = None) -> ScrubResult:
        return self._scrub(replicas, mode="diff")

    def scrub_replica(self, replica: str) -> ScrubResult:
        return self._scrub([replica], mode="replica")

    def _scrub(
        self, replicas: Optional[Sequence[str]], mode: str
    ) -> ScrubResult:
        targets = list(replicas) if replicas is not None else list(self.replicas)
        result = ScrubResult(
            mode=mode, replicas=targets, started_at=self.now
        )
        self._record(
            "scrub-begin",
            mode,
            detail=f"replicas={','.join(targets)} regions={len(self.regions)}",
        )
        result.regions_considered = len(self.regions) * len(targets)
        for region in sorted(self.regions):
            if self.region(region).conflicted:
                continue
            # Metadata-only conflict check: it does not depend on which
            # replica changed, so it must not sit behind the diff shortcut.
            conflict = self._detect_conflict(region, targets, result)
            if conflict:
                result.stopped_on_conflict = True
                result.stopped_reason = self.region(region).conflict_reason
                result.finished_at = self.now
                result.duration = self.now - result.started_at
                self._record(
                    "scrub-end",
                    "halted-on-conflict",
                    region=region,
                    detail=result.stopped_reason or "",
                )
                return result
            for rid in targets:
                replica = self.replicas[rid]
                if not replica.online:
                    continue
                if mode == "diff":
                    actual = replica.region_digest(region)
                    if self.region(region).verified.get(rid) == actual:
                        self.now += DIFF_WALK
                        result.regions_skipped += 1
                        continue
                self._scan_region(region, rid, mode, result)
        result.finished_at = self.now
        result.duration = self.now - result.started_at
        self._record(
            "scrub-end",
            "ok",
            detail=(
                f"regions_scanned={result.regions_scanned} "
                f"blocks_read={result.blocks_read} "
                f"repaired={len(result.repaired)} "
                f"conflicts={len(result.conflicts)}"
            ),
        )
        return result

    def _detect_conflict(
        self, region: str, targets: Sequence[str], result: ScrubResult
    ) -> bool:
        """Return True if ``region`` must halt all automatic processing.

        Two independent signals, both metadata-level and therefore checked
        even for regions the diff log would otherwise skip:

        * a replica holds a version the coordinator never accepted, and
        * two known versions share a counter but not a writer (split brain).
        """
        meta = self.region(region)
        if meta.current is None:
            return False

        for rid in targets:
            replica = self.replicas[rid]
            if not replica.online:
                continue
            unknown = [
                v for v in replica.versions_on_disk(region)
                if v not in meta.versions
            ]
            if unknown:
                return self._enter_conflict(
                    region, rid, unknown, result, "unknown-version"
                )

        by_counter: Dict[int, set] = {}
        for version in meta.versions:
            by_counter.setdefault(version.counter, set()).add(version.writer)
        for counter, writers in by_counter.items():
            if len(writers) > 1:
                versions = sorted(
                    v for v in meta.versions if v.counter == counter
                )
                return self._enter_conflict(
                    region, targets[0] if targets else "coordinator",
                    versions, result, "divergent-counter",
                )
        return False

    def _scan_region(
        self, region: str, rid: str, mode: str, result: ScrubResult
    ) -> None:
        """Verify and repair one replica's copy of ``region``."""
        meta = self.region(region)
        replica = self.replicas[rid]
        entry = meta.entry()
        if entry is None:
            return

        self.now += SEEK
        result.regions_scanned += 1
        refs = [ref for ref in entry.blocks if ref.replica == rid]
        if not refs:
            # Replica is behind: catch up from a verified holder.
            self._catch_up(region, rid, mode, result)
            return

        bad: List[int] = []
        for ref in sorted(refs, key=lambda r: r.index):
            payload, _ = self._read_block(replica, region, meta.current, ref.index)
            result.blocks_read += 1
            if not self._crc_ok(payload, ref.crc):
                bad.append(ref.index)

        if bad:
            result.findings.append(
                {"region": region, "replica": rid, "kind": "bad-blocks",
                 "blocks": bad}
            )
            self._record(
                "scrub-verify", "mismatch", region=region, replica=rid,
                blocks=len(refs), detail=f"bad blocks={bad}",
            )
            repaired = self._repair(region, rid, bad, result)
            if not repaired:
                meta.trusted.discard(rid)
                meta.verified.pop(rid, None)
            self._refresh_recovery(region)
            return

        meta.trusted.add(rid)
        meta.verified[rid] = replica.region_digest(region)
        self._record(
            "scrub-verify", "ok", region=region, replica=rid, blocks=len(refs)
        )
        self._refresh_recovery(region)

    def _enter_conflict(
        self,
        region: str,
        rid: str,
        versions: Iterable[Version],
        result: ScrubResult,
        kind: str,
    ) -> bool:
        meta = self.region(region)
        versions = sorted(versions)
        meta.conflicted = True
        meta.conflict_versions = [str(v) for v in versions]
        meta.conflict_reason = (
            f"{kind}: replica {rid} holds {meta.conflict_versions}; "
            "automatic repair halted pending manual resolution"
        )
        meta.trusted = set()
        meta.recovered_at = None
        finding = {
            "region": region,
            "replica": rid,
            "kind": kind,
            "versions": meta.conflict_versions,
        }
        result.findings.append(finding)
        result.conflicts.append(dict(finding, reason=meta.conflict_reason))
        self._record(
            "conflict-stop", "halted", region=region, replica=rid,
            detail=meta.conflict_reason,
        )
        return True

    # -- repair / catch-up -----------------------------------------------
    def _verified_sources(self, region: str, exclude: Optional[str] = None) -> List[str]:
        meta = self.region(region)
        out = []
        for rid in sorted(meta.trusted):
            if rid == exclude:
                continue
            replica = self.replicas[rid]
            if not replica.online:
                continue
            if meta.verified.get(rid) == replica.region_digest(region):
                out.append(rid)
        return out

    def _repair(
        self, region: str, rid: str, bad: List[int], result: ScrubResult
    ) -> bool:
        meta = self.region(region)
        entry = meta.entry()
        replica = self.replicas[rid]
        sources = self._verified_sources(region, exclude=rid)
        if not sources:
            result.unrecoverable.append(
                {"region": region, "replica": rid, "blocks": bad,
                 "kind": "no-verified-source"}
            )
            self._record(
                "scrub-repair", "unrecoverable", region=region, replica=rid,
                blocks=len(bad),
            )
            return False
        source_id = sources[0]
        source = self.replicas[source_id]
        for index in bad:
            src_ref = next(
                r for r in entry.refs_for(index) if r.replica == source_id
            )
            payload, _ = self._read_block(source, region, meta.current, index)
            result.blocks_read += 1
            if not self._crc_ok(payload, src_ref.crc):
                result.unrecoverable.append(
                    {"region": region, "replica": rid, "blocks": [index],
                     "kind": "source-crc"}
                )
                return False
            self.now += self._cost(replica, WRITE_BLOCK)
            self._tick(replica, region)
            replica.put_block(region, meta.current, index, src_ref.key, payload)
        result.repaired.append(
            {"region": region, "replica": rid, "blocks": len(bad),
             "source": source_id, "kind": "repair"}
        )
        meta.verified[rid] = replica.region_digest(region)
        meta.trusted.add(rid)
        self._record(
            "scrub-repair", "ok", region=region, replica=rid,
            blocks=len(bad), detail=f"from {source_id}",
        )
        return True

    def _catch_up(
        self, region: str, rid: str, mode: str, result: ScrubResult
    ) -> bool:
        meta = self.region(region)
        entry = meta.entry()
        replica = self.replicas[rid]
        sources = self._verified_sources(region, exclude=rid)
        if not sources:
            result.unrecoverable.append(
                {"region": region, "replica": rid, "kind": "no-verified-source"}
            )
            meta.trusted.discard(rid)
            meta.verified.pop(rid, None)
            return False
        source_id = sources[0]
        source = self.replicas[source_id]
        indexes = sorted({ref.index for ref in entry.blocks})
        for index in indexes:
            src_ref = next(
                r for r in entry.refs_for(index) if r.replica == source_id
            )
            payload, _ = self._read_block(source, region, meta.current, index)
            result.blocks_read += 1
            if not self._crc_ok(payload, src_ref.crc):
                result.unrecoverable.append(
                    {"region": region, "replica": rid, "blocks": [index],
                     "kind": "source-crc"}
                )
                meta.trusted.discard(rid)
                return False
            self.now += self._cost(replica, WRITE_BLOCK)
            self._tick(replica, region)
            replica.put_block(region, meta.current, index, src_ref.key, payload)
        result.repaired.append(
            {"region": region, "replica": rid, "blocks": len(indexes),
             "source": source_id, "kind": "catch-up", "mode": mode}
        )
        meta.verified[rid] = replica.region_digest(region)
        meta.trusted.add(rid)
        self._record(
            "scrub-repair", "ok", region=region, replica=rid,
            blocks=len(indexes), detail=f"caught up from {source_id}",
        )
        self._refresh_recovery(region)
        return True

    # -- faults / lifecycle ----------------------------------------------
    def offline(self, rid: str) -> None:
        replica = self.replicas[rid]
        replica.online = False
        self._record("offline", "ok", replica=rid)
        for meta in self.regions.values():
            meta.trusted.discard(rid)
            meta.verified.pop(rid, None)
            if meta.current is not None:
                self._refresh_recovery(meta.region_id)

    def online(self, rid: str) -> None:
        self.replicas[rid].online = True
        # Deliberately does NOT restore trust or verified state.
        self._record("online", "untrusted", replica=rid)

    def inject_lost_blocks(
        self, rid: str, region: str, blocks: Iterable[int]
    ) -> None:
        """Blocks vanish after an ack, behind the coordinator's back."""
        meta = self.region(region)
        if meta.current is None:
            raise RuntimeError("no current version to damage")
        replica = self.replicas[rid]
        for index in blocks:
            replica.drop_block(region, meta.current, index)
        meta.trusted.discard(rid)
        # verified is intentionally left at the pre-loss digest.
        self._refresh_recovery(region)

    def inject_divergent_version(
        self, rid: str, region: str, data: bytes, writer: str = "offline-writer"
    ) -> Version:
        """Give ``rid`` a version the coordinator never accepted.

        If the region has a current version the divergent one reuses its
        counter with a different writer, i.e. a genuine split brain.
        """
        meta = self.region(region)
        counter = meta.current.counter if meta.current else 1
        version = Version(counter, writer)
        replica = self.replicas[rid]
        for index, payload in enumerate(split_blocks(data, self.block_size)):
            replica.put_block(
                region, version, index,
                self._key(region, version, index), payload,
            )
        self._record(
            "inject-divergent", "fault", region=region, replica=rid,
            version=str(version),
        )
        return version

    def slowdown(
        self, rid: str, *, immediately: bool = False, after_blocks: Optional[int] = None
    ) -> None:
        """Make ``rid`` slow, now or after ``after_blocks`` more block I/O."""
        replica = self.replicas[rid]
        if immediately:
            replica.slow = True
        if after_blocks is not None:
            # Relative to the replica's cumulative I/O so the fault can be
            # placed in the middle of a specific verification pass.
            replica.slow_after_blocks = replica.blocks_read + after_blocks
        self._record(
            "slowdown", "fault", replica=rid,
            detail=f"immediate={immediately} after_blocks={after_blocks}",
        )

    def recover_slowdown(self, rid: str) -> None:
        replica = self.replicas[rid]
        replica.slow = False
        replica.slow_after_blocks = None
        self._record("slowdown", "cleared", replica=rid)

    def resolve_conflict_manual(
        self, region: str, data: bytes, writer: str = "operator"
    ) -> WriteResult:
        meta = self.region(region)
        if not meta.conflicted:
            raise RuntimeError(f"region {region} is not conflicted")
        meta.conflicted = False
        meta.conflict_versions = []
        meta.conflict_reason = None
        # An operator decision removes divergent copies from disk; only then
        # may a normal write proceed.  Nothing about this is automatic.
        for replica in self.replicas.values():
            for version in list(replica.disk.get(region, {})):
                if version not in meta.versions:
                    replica.clear_version(region, version)
        self._record("conflict-resolve", "manual", region=region, detail=writer)
        return self.write(region, data, writer=writer)

    # -- reporting -------------------------------------------------------
    def report(self) -> dict:
        return {
            "now": self.now,
            "rf": self.rf,
            "regions": {
                region: self.redundancy(region) for region in sorted(self.regions)
            },
            "log": [step.to_dict() for step in self.log],
        }

    def log_lines(self) -> List[str]:
        return [step.line() for step in self.log]
