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
"""

from __future__ import annotations

import hashlib
from array import array
from collections import OrderedDict
from collections.abc import Sequence

Key = bytes


def block_key(parent: Key, tokens: Sequence[int]) -> Key:
    """Identify a full block by its own tokens and everything before it.

    A KV entry depends on every earlier token, so two blocks with equal tokens but
    different histories must not match. Chaining the parent key captures that. The hash
    is cryptographic because a collision would silently serve another request's context.
    """
    return hashlib.blake2b(parent + array("q", tokens).tobytes(), digest_size=16).digest()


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


class KVCache:
    """Per-request block tables on top of the allocator."""

    def __init__(self, num_blocks: int, block_size: int, prefix_caching: bool = True) -> None:
        self.allocator = BlockAllocator(num_blocks)
        self.block_size = block_size
        self.prefix_caching = prefix_caching
        self._tables: dict[int, list[int]] = {}
        self._keys: dict[int, list[Key]] = {}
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
            keys.append(block_key(keys[-1] if keys else b"", tokens[i * size : (i + 1) * size]))
        return keys

    def _match(self, request_id: int, tokens: Sequence[int]) -> list[int]:
        """Longest run of cached blocks, always leaving one token to compute.

        The last token must go through the model even on a full hit, because its logits
        are what we sample from.
        """
        if not self.prefix_caching:
            return []
        matched = []
        for key in self._extend_keys(request_id, tokens, (len(tokens) - 1) // self.block_size):
            block = self.allocator.lookup(key)
            if block is None:
                break
            matched.append(block)
        return matched

    def admit(self, request_id: int, tokens: Sequence[int], reserve: int = 0) -> int | None:
        """Start a request if all of `tokens` fits with `reserve` blocks left over.

        Returns how many tokens were already cached, or None if it does not fit. Blocks for
        the uncached part are not taken yet; `grow` does that chunk by chunk.
        """
        if request_id in self._tables:
            raise ValueError(f"request {request_id} already admitted")
        matched = self._match(request_id, tokens)
        # Matched blocks nobody is using sit in the free pool, so taking them uses it up too.
        revived = sum(self.allocator._ref[b] == 0 for b in matched)
        needed = self.blocks_for(len(tokens)) - len(matched)
        if needed + revived + reserve > self.allocator.num_free:
            return None
        for block in matched:
            self.allocator.retain(block)
        self._tables[request_id] = matched
        self._published[request_id] = len(matched)
        return len(matched) * self.block_size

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
