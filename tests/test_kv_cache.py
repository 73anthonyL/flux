import random

import pytest

from flux.kv_cache import BlockAllocator, KVCache, block_key


def test_blank_blocks_are_used_before_cached_ones():
    a = BlockAllocator(3)
    cached = a.allocate()
    a.publish(cached, b"k")
    a.release(cached)
    a.allocate(), a.allocate()
    assert a.lookup(b"k") == cached
    assert a.evictions == 0
    a.allocate()
    assert a.lookup(b"k") is None
    assert a.evictions == 1


def test_retained_block_is_never_handed_out():
    a = BlockAllocator(2)
    shared = a.allocate()
    a.publish(shared, b"k")
    a.release(shared)
    a.retain(shared)
    assert a.allocate() != shared
    with pytest.raises(MemoryError):
        a.allocate()


def test_double_release_is_an_error():
    a = BlockAllocator(1)
    block = a.allocate()
    a.release(block)
    with pytest.raises(ValueError):
        a.release(block)


def test_key_depends_on_history():
    assert block_key(block_key(b"", [1, 2]), [3, 4]) != block_key(block_key(b"", [9, 2]), [3, 4])


def test_allocator_random_operations_keep_invariants():
    rng = random.Random(0)
    a = BlockAllocator(12)
    held: list[int] = []
    for step in range(20_000):
        action = rng.random()
        if action < 0.4 and a.num_free:
            block = a.allocate()
            assert block not in held, "handed out a block that is in use"
            held.append(block)
        elif action < 0.6 and held:
            a.publish(rng.choice(held), str(rng.randrange(30)).encode())
        elif action < 0.7:
            block = a.lookup(str(rng.randrange(30)).encode())
            if block is not None:
                a.retain(block)
                held.append(block)
        elif held:
            a.release(held.pop(rng.randrange(len(held))))
        if step % 10 == 0:
            a.check()
        assert a.num_free == 12 - len(set(held))


def run_prompt(cache: KVCache, request_id: int, tokens: list[int]) -> int:
    cached = cache.admit(request_id, tokens)
    assert cached is not None
    assert cache.grow(request_id, len(tokens))
    cache.commit(request_id, tokens, len(tokens))
    return cached


def test_shared_prefix_shares_blocks_and_diverges_after():
    cache = KVCache(num_blocks=16, block_size=4)
    prefix = list(range(8))
    assert run_prompt(cache, 1, prefix + [100, 101]) == 0
    assert run_prompt(cache, 2, prefix + [200, 201]) == 8
    assert cache.table(1)[:2] == cache.table(2)[:2]
    assert cache.table(1)[2] != cache.table(2)[2]


def test_full_hit_still_leaves_a_token_to_compute():
    cache = KVCache(num_blocks=8, block_size=4)
    tokens = list(range(8))
    run_prompt(cache, 1, tokens)
    assert cache.admit(2, tokens) == 4


def test_eviction_removes_the_tail_of_a_prefix_first():
    cache = KVCache(num_blocks=4, block_size=4)
    run_prompt(cache, 1, list(range(12)))
    cache.release(1)
    run_prompt(cache, 2, [90, 91, 92, 93, 94])  # one blank block plus one eviction
    cache.release(2)
    assert cache.admit(3, list(range(12)) + [50]) == 8


def test_admission_counts_revived_blocks():
    """Reviving cached blocks uses up free space, so it must count against the request."""
    cache = KVCache(num_blocks=4, block_size=4)
    run_prompt(cache, 1, list(range(8)))
    cache.release(1)
    run_prompt(cache, 2, [90])
    # 13 tokens need 4 blocks. Two are cached, but only 3 blocks are free in total.
    assert cache.admit(3, list(range(8)) + [1, 2, 3, 4, 5]) is None
    cache.allocator.check()
