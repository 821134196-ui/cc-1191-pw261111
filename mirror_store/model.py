"""Data model for a locally mirrored, versioned block store.

The model deliberately keeps three different notions apart:

* what the coordinator *believes* a region should contain (``RegionMeta`` and
  ``VersionEntry``),
* what a replica *actually* has on disk (``Replica.disk``/``Replica.storage``),
* what the coordinator last *verified* on a replica (``RegionMeta.verified``,
  the durable per-replica diff log used by diff-based scrubbing).

``RegionMeta.trusted`` is the set of replicas whose copy of the *current*
version was established at write time (honest read-back ack) or by a later
scrub.  Only trusted copies may serve reads.  Going offline invalidates trust,
so a copy coming back from an offline period can never "rejoin" reads just
because the region overall looks healthy -- it must be verified first.

``RegionMeta.verified`` is the per-replica digest the coordinator last
confirmed.  Scrubbing compares it with the replica's *actual* digest; a silent
torn write or a block lost after the ack changes the actual digest without
changing ``trusted``, so a diff scrub can find it without reading every region.
"""

from __future__ import annotations

import hashlib
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


BLOCK_SIZE = 4096


def split_blocks(data: bytes, block_size: int = BLOCK_SIZE) -> List[bytes]:
    if not data:
        return []
    return [data[i : i + block_size] for i in range(0, len(data), block_size)]


def crc32(payload: bytes) -> int:
    return zlib.crc32(payload) & 0xFFFFFFFF


@dataclass(frozen=True, order=True)
class Version:
    """A region version.

    Ordering is ``(counter, writer)``.  Two versions with the same counter but
    different writers are *divergent*: they are not comparable as "newer" and
    must never be merged automatically.
    """

    counter: int
    writer: str

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"v{self.counter}@{self.writer}"


@dataclass(frozen=True)
class BlockRef:
    """Where one block of one version is expected to live."""

    index: int
    replica: str
    key: str
    crc: int
    size: int


@dataclass
class VersionEntry:
    version: Version
    digest: str
    blocks: Tuple[BlockRef, ...] = ()

    def refs_for(self, index: int) -> Tuple[BlockRef, ...]:
        return tuple(ref for ref in self.blocks if ref.index == index)

    def holders(self) -> List[str]:
        return sorted({ref.replica for ref in self.blocks})

    def block_count(self) -> int:
        return max((ref.index for ref in self.blocks), default=-1) + 1


@dataclass
class RegionMeta:
    region_id: str
    versions: Dict[Version, VersionEntry] = field(default_factory=dict)
    current: Optional[Version] = None
    conflicted: bool = False
    conflict_versions: List[str] = field(default_factory=list)
    conflict_reason: Optional[str] = None
    # Replicas whose copy of ``current`` is known to be complete and CRC-clean.
    trusted: set = field(default_factory=set)
    # First moment (virtual seconds) at which every block of ``current`` had
    # ``rf`` verified holders; None while redundancy is not restored.
    recovered_at: Optional[int] = None
    # Replica id -> digest of that replica's region as of the last successful
    # verification.  This is the coordinator side of the per-replica diff log.
    verified: Dict[str, str] = field(default_factory=dict)

    def entry(self) -> Optional[VersionEntry]:
        if self.current is None:
            return None
        return self.versions.get(self.current)


@dataclass
class Replica:
    replica_id: str
    online: bool = True
    base_slow: bool = False
    slow_factor: int = 8
    slow_after_blocks: Optional[int] = None
    slow: bool = False
    blocks_read: int = 0
    # Physical block storage, keyed by block key.
    storage: Dict[str, bytes] = field(default_factory=dict)
    # Logical layout: region -> version -> block index -> key in ``storage``.
    disk: Dict[str, Dict[Version, Dict[int, str]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.slow = self.base_slow

    # -- physical disk ---------------------------------------------------
    def put_block(
        self, region: str, version: Version, index: int, key: str, payload: bytes
    ) -> None:
        self.storage[key] = payload
        self.disk.setdefault(region, {}).setdefault(version, {})[index] = key

    def drop_block(self, region: str, version: Version, index: int) -> bool:
        layout = self.disk.get(region, {}).get(version, {})
        key = layout.pop(index, None)
        if key is not None:
            self.storage.pop(key, None)
            return True
        return False

    def clear_version(self, region: str, version: Version) -> int:
        layout = self.disk.get(region, {}).pop(version, {})
        for key in layout.values():
            self.storage.pop(key, None)
        return len(layout)

    def block_payload(self, region: str, version: Version, index: int) -> Optional[bytes]:
        key = self.disk.get(region, {}).get(version, {}).get(index)
        if key is None:
            return None
        return self.storage.get(key)

    def versions_on_disk(self, region: str) -> List[Version]:
        return sorted(self.disk.get(region, {}))

    # -- diff log / digest ----------------------------------------------
    def region_digest(self, region: str) -> str:
        """Digest of everything this replica has for ``region``.

        Missing blocks are encoded explicitly so that a torn write changes the
        digest and therefore becomes a diff-scan candidate.
        """
        h = hashlib.sha256()
        for version in sorted(self.disk.get(region, {})):
            h.update(str(version).encode())
            layout = self.disk[region][version]
            for index in sorted(layout):
                payload = self.storage.get(layout[index])
                marker = "X" if payload is None else crc32(payload)
                h.update(f"|{index}:{marker}".encode())
            h.update(b";")
        return h.hexdigest()[:16]
