"""Paged KV-cache memory: which physical block holds which tokens, and who is using it.

This file only does bookkeeping. The tensors live in the executor, so the same
allocator runs under the real model and under the simulator.

A block is in exactly one of three states:

    in use    ref > 0.   At least one request reads it. Never evicted.
    cached    ref == 0, has a key.  Nobody reads it, but its contents are still valid,
              so a later request with the same prefix can take it back for free.
    blank     ref == 0, no key.  Contents are garbage.

Cached and blank blocks are both "free": either can be handed out. Blank ones go
first, then cached ones in least-recently-released order.

There can be a second, larger store in main memory. A cached block that is handed out is
copied there first, and a prompt that needs it later gets a copy back, which is much faster
than computing it again.
"""

from __future__ import annotations

import hashlib
from array import array
from collections import OrderedDict
from collections.abc import Callable, Sequence

Key = bytes


def block_key(parent: Key, tokens: Sequence[int]) -> Key:
    """Identify a full block by its own tokens and everything before it.

    A KV entry depends on every earlier token, so two blocks with equal tokens but
    different histories must not match. Chaining the parent key captures that. The hash
    is cryptographic because a collision would silently serve another request's context.
    """
    return hashlib.blake2b(parent + array("q", tokens).tobytes(), digest_size=16).digest()


def version_key(name: str) -> Key:
    """Stands before the first block of a fine-tuned version of the model."""
    return hashlib.blake2b(name.encode(), digest_size=16, person=b"version").digest()


class BlockAllocator:
    """Reference-counted fixed-size blocks with an LRU over the reusable ones."""

    def __init__(self, num_blocks: int) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        self.num_blocks = num_blocks
        self._ref = [0] * num_blocks
        self._key: list[Key | None] = [None] * num_blocks
        self._by_key: dict[Key, int] = {}
        # Front is handed out next.
        self._free: OrderedDict[int, None] = OrderedDict.fromkeys(range(num_blocks))
        self.evictions = 0
        self.on_eviction: Callable[[Key, int], None] = lambda key, block: None

    @property
    def num_free(self) -> int:
        return len(self._free)

    def allocate(self) -> int:
        """Take a block for new contents, evicting the oldest cached one if needed."""
        if not self._free:
            raise MemoryError("no free KV blocks")
        block, _ = self._free.popitem(last=False)
        key = self._key[block]
        if key is not None:
            del self._by_key[key]
            self._key[block] = None
            self.evictions += 1
            self.on_eviction(key, block)
        self._ref[block] = 1
        return block

    def lookup(self, key: Key) -> int | None:
        return self._by_key.get(key)

    def retain(self, block: int) -> None:
        """Add a reader. Reviving a cached block takes it out of the free pool."""
        if self._ref[block] == 0:
            if self._key[block] is None:
                raise ValueError(f"block {block} is blank and cannot be retained")
            del self._free[block]
        self._ref[block] += 1

    def release(self, block: int) -> None:
        if self._ref[block] <= 0:
            raise ValueError(f"block {block} released more times than retained")
        self._ref[block] -= 1
        if self._ref[block] == 0:
            self._free[block] = None
            if self._key[block] is None:
                self._free.move_to_end(block, last=False)

    def publish(self, block: int, key: Key) -> None:
        """Make a full, computed block findable. The first copy of a key wins."""
        if self._ref[block] <= 0:
            raise ValueError("only a block in use can be published")
        if key in self._by_key or self._key[block] is not None:
            return
        self._key[block] = key
        self._by_key[key] = block

    def usage(self) -> dict[str, int]:
        """How many blocks are in use, are used by more than one request, or only kept for later.
        Any thread may ask, so the counts can be off by the changes of a moment."""
        kept = sum(
            not ref and key is not None for ref, key in zip(self._ref, self._key, strict=True)
        )
        shared = sum(ref > 1 for ref in self._ref)
        used = self.num_blocks - self.num_free
        return {"blocks": self.num_blocks, "used": used, "shared": shared, "kept": kept}

    def check(self) -> None:
        """Raise if any invariant is broken. Used by the tests after every operation."""
        for block in range(self.num_blocks):
            if (self._ref[block] == 0) != (block in self._free):
                raise AssertionError(f"block {block}: ref {self._ref[block]} disagrees with free")
            key = self._key[block]
            if key is not None and self._by_key.get(key) != block:
                raise AssertionError(f"block {block}: key does not map back to it")
        if len(self._by_key) != sum(k is not None for k in self._key):
            raise AssertionError("key index has stale entries")


class MainMemory:
    """Which slot of main memory holds which block, and what has to be copied.

    The scheduler decides on copies while it plans a step. They happen when the step starts, all
    saves before all loads, and before the model writes anything. So two things need care. A slot
    that will be loaded from must not be given to another block by a save of the same step. And a
    block that is handed out again must not still be filled by an earlier load.
    """

    def __init__(self, num_slots: int) -> None:
        self.num_slots = num_slots
        self._slot: OrderedDict[Key, int] = OrderedDict()  # least recently used first
        self._blank = list(range(num_slots))
        self._pinned: set[int] = set()  # will be loaded from when the step starts
        self.saves: dict[int, int] = {}  # slot -> the block to copy into it
        self.loads: dict[int, int] = {}  # block -> the slot to copy into it
        self.saved = self.loaded = 0

    def __contains__(self, key: Key) -> bool:
        return key in self._slot

    def save(self, key: Key, block: int) -> None:
        """The block will be overwritten. Keep its contents, unless they are here already."""
        self.loads.pop(block, None)
        if key in self._slot:
            self._slot.move_to_end(key)
            return
        if not self._blank:
            oldest = next((k for k, slot in self._slot.items() if slot not in self._pinned), None)
            if oldest is None:
                return
            self._blank.append(self._slot.pop(oldest))
        slot = self._slot[key] = self._blank.pop()
        self.saves[slot] = block

    def pin(self, keys: Sequence[Key]) -> None:
        """Keep these blocks until the step starts."""
        for key in keys:
            self._slot.move_to_end(key)
            self._pinned.add(self._slot[key])

    def load(self, key: Key, block: int) -> None:
        self.loads[block] = self._slot[key]

    def take(self) -> tuple[dict[int, int], dict[int, int]]:
        """The copies for the step that starts now: slot -> block, and then block -> slot."""
        saves, loads = self.saves, self.loads
        self.saved += len(saves)
        self.loaded += len(loads)
        self.saves, self.loads = {}, {}
        self._pinned.clear()
        return saves, loads

    def check(self) -> None:
        """Raise if any invariant is broken. Used by the tests after every operation."""
        used = list(self._slot.values())
        if sorted(used + self._blank) != list(range(self.num_slots)):
            raise AssertionError("every slot must be blank or hold one block")
        if not set(self.loads.values()) <= self._pinned <= set(used):
            raise AssertionError("a slot that will be loaded from could be given away")
        if not self.saves.keys() <= set(used):
            raise AssertionError("a block is saved into a slot that nobody could find")


class KVCache:
    """Per-request block tables on top of the allocator."""

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        prefix_caching: bool = True,
        main_memory: MainMemory | None = None,
    ) -> None:
        self.allocator = BlockAllocator(num_blocks)
        self.block_size = block_size
        self.prefix_caching = prefix_caching
        self.main_memory = main_memory
        if main_memory is not None:
            self.allocator.on_eviction = main_memory.save
        self._tables: dict[int, list[int]] = {}
        self._keys: dict[int, list[Key]] = {}
        self._first_parent: dict[int, Key] = {}
        self._published: dict[int, int] = {}

    def blocks_for(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)

    def table(self, request_id: int) -> list[int]:
        return self._tables[request_id]

    def _extend_keys(self, request_id: int, tokens: Sequence[int], count: int) -> list[Key]:
        keys = self._keys.setdefault(request_id, [])
        size = self.block_size
        while len(keys) < count:
            i = len(keys)
            parent = keys[-1] if keys else self._first_parent.get(request_id, b"")
            keys.append(block_key(parent, tokens[i * size : (i + 1) * size]))
        return keys

    @property
    def tokens_to_copy(self) -> int:
        """Between the GPU and main memory, when the next step starts."""
        memory = self.main_memory
        return self.block_size * (len(memory.saves) + len(memory.loads)) if memory else 0

    def _match(self, request_id: int, tokens: Sequence[int]) -> list[tuple[Key, int | None]]:
        """Longest run of cached blocks, always leaving one token to compute. Blocks that are only
        in main memory are None.

        The last token must go through the model even on a full hit, because its logits
        are what we sample from.
        """
        if not self.prefix_caching:
            return []
        matched = []
        for key in self._extend_keys(request_id, tokens, (len(tokens) - 1) // self.block_size):
            block = self.allocator.lookup(key)
            if block is None and (self.main_memory is None or key not in self.main_memory):
                break
            matched.append((key, block))
        return matched

    def admit(
        self,
        request_id: int,
        tokens: Sequence[int],
        reserve: int = 0,
        version: str = "",
        reuse: bool = True,
    ) -> int | None:
        """Start a request if all of `tokens` fits with `reserve` blocks left over.

        Returns how many tokens were already cached, or None if it does not fit. Blocks for
        the uncached part are not taken yet; `grow` does that chunk by chunk. Blocks for what
        comes from main memory are taken, and their contents will be there when the step runs.
        Requests only share entries if the same `version` of the model computes them. Without
        `reuse`, it counts as if nothing was cached.
        """
        if request_id in self._tables:
            raise ValueError(f"request {request_id} already admitted")
        if version:
            self._first_parent[request_id] = version_key(version)
        matched = self._match(request_id, tokens) if reuse else []
        here = [block for _, block in matched if block is not None]
        # Matched blocks nobody is using sit in the free pool, so taking them uses it up too.
        revived = sum(self.allocator._ref[b] == 0 for b in here)
        needed = self.blocks_for(len(tokens)) - len(here)
        if needed + revived + reserve > self.allocator.num_free:
            return None
        # Making room for the others may evict blocks and overwrite slots, but none of these.
        for block in here:
            self.allocator.retain(block)
        if len(here) < len(matched):
            self.main_memory.pin([key for key, block in matched if block is None])
        self._tables[request_id] = [
            self._fetch(key) if block is None else block for key, block in matched
        ]
        self._published[request_id] = len(matched)
        return len(matched) * self.block_size

    def _fetch(self, key: Key) -> int:
        block = self.allocator.allocate()
        self.main_memory.load(key, block)
        self.allocator.publish(block, key)
        return block

    def grow(self, request_id: int, num_tokens: int, reserve: int = 0) -> bool:
        """Make room for `num_tokens` in total, leaving `reserve` blocks. All or nothing."""
        table = self._tables[request_id]
        missing = self.blocks_for(num_tokens) - len(table)
        if missing > 0 and missing + reserve > self.allocator.num_free:
            return False
        for _ in range(missing):
            table.append(self.allocator.allocate())
        return True

    def commit(self, request_id: int, tokens: Sequence[int], num_computed: int) -> None:
        """Publish blocks that became full. Call only after their KV entries were written."""
        if not self.prefix_caching:
            return
        full = num_computed // self.block_size
        keys = self._extend_keys(request_id, tokens, full)
        table = self._tables[request_id]
        for i in range(self._published[request_id], full):
            self.allocator.publish(table[i], keys[i])
        self._published[request_id] = max(full, self._published[request_id])

    def release(self, request_id: int, forget: bool = True) -> None:
        """Drop a request's blocks, last block first.

        A block is useless without the ones before it, so the tail should be evicted before
        the head. Releasing in reverse puts them in the LRU in that order. `forget=False`
        keeps the hashes of a preempted request, which will come back with the same tokens.
        """
        for block in reversed(self._tables.pop(request_id)):
            self.allocator.release(block)
        del self._published[request_id]
        if forget:
            self.forget(request_id)

    def forget(self, request_id: int) -> None:
        """Drop the hashes of a request that holds no blocks and will not come back."""
        self._keys.pop(request_id, None)
        self._first_parent.pop(request_id, None)
