"""
cache_core.py — Core Cache Hierarchy Simulator
Simulates L1/L2 cache with configurable size, associativity, replacement policy.
Measures AMAT, hit/miss rates, and IPC impact.
Author: Cache Hierarchy Performance Simulator
"""

from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import math


# ──────────────────────────────────────────────
#  Enums
# ──────────────────────────────────────────────

class ReplacementPolicy(Enum):
    LRU  = "LRU"
    FIFO = "FIFO"
    RAND = "RANDOM"


class WritePolicy(Enum):
    WRITE_BACK    = "write_back"
    WRITE_THROUGH = "write_through"


class AccessType(Enum):
    READ  = "READ"
    WRITE = "WRITE"


# ──────────────────────────────────────────────
#  Cache Configuration
# ──────────────────────────────────────────────

@dataclass
class CacheConfig:
    """Fully describes one cache level."""
    name:           str              = "L1"
    size_kb:        int              = 32        # total cache size in KB
    block_size_b:   int              = 64        # block/line size in bytes
    associativity:  int              = 4         # ways; 1=direct-mapped, 0=fully-associative
    hit_latency:    int              = 4         # cycles
    miss_penalty:   int              = 12        # cycles to next level (or memory)
    replacement:    ReplacementPolicy = ReplacementPolicy.LRU
    write_policy:   WritePolicy       = WritePolicy.WRITE_BACK

    # ── derived ──
    @property
    def num_blocks(self) -> int:
        return (self.size_kb * 1024) // self.block_size_b

    @property
    def num_sets(self) -> int:
        ways = self.associativity if self.associativity > 0 else self.num_blocks
        return max(1, self.num_blocks // ways)

    @property
    def offset_bits(self) -> int:
        return int(math.log2(self.block_size_b))

    @property
    def index_bits(self) -> int:
        return int(math.log2(self.num_sets)) if self.num_sets > 1 else 0

    @property
    def tag_bits(self) -> int:
        return 64 - self.index_bits - self.offset_bits

    def __post_init__(self):
        assert self.block_size_b and (self.block_size_b & (self.block_size_b - 1)) == 0, \
            "block_size_b must be a power of 2"
        assert self.size_kb > 0


# ──────────────────────────────────────────────
#  Cache Block (single cache line)
# ──────────────────────────────────────────────

@dataclass
class CacheBlock:
    tag:      int  = 0
    valid:    bool = False
    dirty:    bool = False


# ──────────────────────────────────────────────
#  Cache Set (one row of ways)
# ──────────────────────────────────────────────

class CacheSet:
    """Manages N ways with the configured replacement policy."""

    def __init__(self, ways: int, policy: ReplacementPolicy):
        self.ways   = ways
        self.policy = policy
        # OrderedDict: tag -> CacheBlock  (LRU/FIFO order preserved)
        self._store: OrderedDict[int, CacheBlock] = OrderedDict()

    # ── Public API ──────────────────────────────

    def lookup(self, tag: int) -> Optional[CacheBlock]:
        """Return block on hit, None on miss. Updates LRU order."""
        if tag in self._store:
            if self.policy == ReplacementPolicy.LRU:
                self._store.move_to_end(tag)      # most-recently used → back
            return self._store[tag]
        return None

    def insert(self, tag: int, dirty: bool = False) -> Optional[CacheBlock]:
        """
        Insert a new block. If the set is full, evict according to policy.
        Returns the evicted block (so caller can handle writeback), or None.
        """
        evicted: Optional[CacheBlock] = None

        if len(self._store) >= self.ways:
            evicted = self._evict()

        block = CacheBlock(tag=tag, valid=True, dirty=dirty)
        self._store[tag] = block
        if self.policy == ReplacementPolicy.LRU:
            self._store.move_to_end(tag)
        return evicted

    def update_dirty(self, tag: int, dirty: bool):
        if tag in self._store:
            self._store[tag].dirty = dirty

    def invalidate(self, tag: int):
        self._store.pop(tag, None)

    # ── Internal ────────────────────────────────

    def _evict(self) -> CacheBlock:
        if self.policy in (ReplacementPolicy.LRU, ReplacementPolicy.FIFO):
            # LRU: front = least recently used; FIFO: front = oldest inserted
            evict_tag, evict_block = next(iter(self._store.items()))
        else:  # RANDOM
            import random
            evict_tag = random.choice(list(self._store.keys()))
            evict_block = self._store[evict_tag]

        del self._store[evict_tag]
        return evict_block


# ──────────────────────────────────────────────
#  Statistics Container
# ──────────────────────────────────────────────

@dataclass
class CacheStats:
    name:          str = ""
    reads:         int = 0
    writes:        int = 0
    read_hits:     int = 0
    write_hits:    int = 0
    read_misses:   int = 0
    write_misses:  int = 0
    evictions:     int = 0
    writebacks:    int = 0
    total_cycles:  int = 0   # cycles consumed by this cache level

    # ── Derived metrics ──────────────────────────

    @property
    def accesses(self):   return self.reads + self.writes
    @property
    def hits(self):       return self.read_hits + self.write_hits
    @property
    def misses(self):     return self.read_misses + self.write_misses
    @property
    def hit_rate(self):   return self.hits / self.accesses if self.accesses else 0.0
    @property
    def miss_rate(self):  return 1.0 - self.hit_rate

    def summary(self) -> dict:
        return {
            "name":         self.name,
            "accesses":     self.accesses,
            "hits":         self.hits,
            "misses":       self.misses,
            "hit_rate_%":   round(self.hit_rate  * 100, 2),
            "miss_rate_%":  round(self.miss_rate * 100, 2),
            "evictions":    self.evictions,
            "writebacks":   self.writebacks,
        }


# ──────────────────────────────────────────────
#  Cache Level
# ──────────────────────────────────────────────

class Cache:
    """
    One level of cache (e.g. L1 or L2).
    Supports hierarchical chaining: set `next_level` to forward misses.
    """

    def __init__(self, config: CacheConfig):
        self.cfg   = config
        self.stats = CacheStats(name=config.name)
        self.next_level: Optional["Cache"] = None   # L2, or None → DRAM

        ways = config.associativity if config.associativity > 0 else config.num_blocks
        self._sets = [CacheSet(ways, config.replacement) for _ in range(config.num_sets)]

    # ── Address Decomposition ────────────────────

    def _decompose(self, addr: int):
        offset = addr & ((1 << self.cfg.offset_bits) - 1)
        index  = (addr >> self.cfg.offset_bits) & ((1 << self.cfg.index_bits) - 1) \
                 if self.cfg.index_bits else 0
        tag    = addr >> (self.cfg.offset_bits + self.cfg.index_bits)
        return tag, index, offset

    # ── Core Access ──────────────────────────────

    def access(self, addr: int, atype: AccessType) -> int:
        """
        Simulate a cache access.
        Returns the latency (cycles) consumed by THIS access.
        """
        tag, idx, _ = self._decompose(addr)
        cache_set   = self._sets[idx]

        if atype == AccessType.READ:
            self.stats.reads += 1
        else:
            self.stats.writes += 1

        block = cache_set.lookup(tag)

        if block is not None:
            # ── HIT ──────────────────────────────
            if atype == AccessType.READ:
                self.stats.read_hits += 1
            else:
                self.stats.write_hits += 1
                if self.cfg.write_policy == WritePolicy.WRITE_BACK:
                    cache_set.update_dirty(tag, dirty=True)
                else:
                    # write-through: propagate to next level
                    if self.next_level:
                        self.next_level.access(addr, AccessType.WRITE)

            latency = self.cfg.hit_latency

        else:
            # ── MISS ─────────────────────────────
            if atype == AccessType.READ:
                self.stats.read_misses += 1
            else:
                self.stats.write_misses += 1

            # Fetch from next level (recursive)
            next_latency = self.cfg.miss_penalty
            if self.next_level:
                next_latency = self.next_level.access(addr, AccessType.READ)

            # Install block; handle eviction writeback
            dirty_on_insert = (atype == AccessType.WRITE and
                               self.cfg.write_policy == WritePolicy.WRITE_BACK)
            evicted = cache_set.insert(tag, dirty=dirty_on_insert)

            if evicted and evicted.dirty:
                self.stats.writebacks += 1
                if self.next_level:
                    self.next_level.access(addr, AccessType.WRITE)
            if evicted:
                self.stats.evictions += 1

            latency = self.cfg.hit_latency + next_latency

        self.stats.total_cycles += latency
        return latency

    # ── AMAT formula ────────────────────────────

    def amat(self) -> float:
        """
        Average Memory Access Time (cycles).
        AMAT = Hit_Time + Miss_Rate × Miss_Penalty
        For a hierarchy this is applied recursively.
        """
        if self.next_level:
            next_amat = self.next_level.amat()
        else:
            next_amat = self.cfg.miss_penalty

        return self.cfg.hit_latency + self.stats.miss_rate * (
            self.cfg.miss_penalty + next_amat
        )

    def reset(self):
        self.stats = CacheStats(name=self.cfg.name)
        ways = self.cfg.associativity if self.cfg.associativity > 0 else self.cfg.num_blocks
        self._sets = [CacheSet(ways, self.cfg.replacement) for _ in range(self.cfg.num_sets)]
        if self.next_level:
            self.next_level.reset()


# ──────────────────────────────────────────────
#  Hierarchy Builder (convenience)
# ──────────────────────────────────────────────

def build_hierarchy(l1_cfg: CacheConfig, l2_cfg: CacheConfig) -> Cache:
    """Wire L1 → L2 and return the L1 (top of hierarchy)."""
    l2 = Cache(l2_cfg)
    l1 = Cache(l1_cfg)
    l1.next_level = l2
    return l1
