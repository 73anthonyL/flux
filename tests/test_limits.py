"""Who may ask, how often, and for how much."""

import asyncio
import json

import pytest

from flux.limits import Limits, Refused, read_keys
from flux.router import read_head


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


def ask(limits: Limits, address: str = "1.1.1.1", **headers: str) -> int:
    """The status that a request gets."""
    try:
        limits.admit(headers, address)
    except Refused as refused:
        return refused.status
    return 200


def test_a_burst_is_fine_and_then_the_rate_counts():
    clock = Clock()
    limits = Limits(per_minute=30, burst=3, clock=clock)
    assert [ask(limits) for _ in range(5)] == [200, 200, 200, 429, 429]
    assert ask(limits, "2.2.2.2") == 200  # everybody has a bucket of their own
    with pytest.raises(Refused) as refused:
        limits.admit({}, "1.1.1.1")
    assert refused.value.wait == 2  # seconds for one request at 30 per minute
    clock.now = 1.0
    with pytest.raises(Refused) as refused:
        limits.admit({}, "1.1.1.1")
    assert refused.value.wait == 1  # half of it has passed
    clock.now = 2.0
    assert [ask(limits) for _ in range(2)] == [200, 429]
    clock.now = 1000.0  # a long rest gives no more than a full bucket
    assert [ask(limits) for _ in range(4)] == [200, 200, 200, 429]


def test_nobody_is_told_to_come_back_too_early():
    limits = Limits(per_minute=40, burst=1, clock=Clock())
    assert ask(limits) == 200
    with pytest.raises(Refused) as refused:
        limits.admit({}, "1.1.1.1")
    assert refused.value.wait == 2  # it takes 1.5 seconds, and the header only knows whole ones


def test_a_flood_of_clients_does_not_fill_the_memory(monkeypatch):
    monkeypatch.setattr(Limits, "MOST_CLIENTS", 10)
    clock = Clock()
    limits = Limits(per_minute=1, burst=2, clock=clock)
    assert [ask(limits, "busy") for _ in range(3)] == [200, 200, 429]
    for i in range(9):
        ask(limits, f"first {i}")
    clock.now = 60.0  # those are full again and the busy one is not
    ask(limits, "new")
    assert set(limits.buckets) == {"busy", "new"}
    for i in range(50):
        ask(limits, f"second {i}")
    assert len(limits.buckets) <= 10


def test_who_was_away_for_longest_is_forgotten_first(monkeypatch):
    monkeypatch.setattr(Limits, "MOST_CLIENTS", 3)
    clock = Clock()
    limits = Limits(per_minute=1, burst=2, clock=clock)
    for clock.now, who in enumerate(["ann", "bob", "cid", "ann"]):  # noqa: B020
        assert ask(limits, who) == 200
    assert {*limits.buckets} == {"ann", "bob", "cid"}  # who is known needs no room
    assert ask(limits, "ann") == 429  # and does not get a new bucket either
    ask(limits, "new")
    assert {*limits.buckets} == {"ann", "cid", "new"}


def test_a_key_is_needed_if_there_are_any(tmp_path):
    (tmp_path / "keys").write_text("ann secret-1\n\nbob secret-2\n")
    limits = Limits(read_keys(tmp_path / "keys"), per_minute=1, burst=1)
    assert limits.admit({"authorization": "Bearer secret-1"}, "1.1.1.1") == "ann"
    assert ask(limits, "2.2.2.2", authorization="Bearer secret-1") == 429  # from anywhere
    assert ask(limits, authorization="bearer secret-2") == 200
    for wrong in ("", "Bearer", "Bearer secret", "Basic secret-1", "secret-1"):
        assert ask(limits, authorization=wrong) == 401
    assert ask(limits) == 401
    (tmp_path / "keys").write_text("only-a-name\n")
    with pytest.raises(ValueError, match="a name and a key"):
        read_keys(tmp_path / "keys")


def test_only_what_the_proxy_says_about_the_address_counts():
    limits = Limits(per_minute=1, burst=1, client_header="X-Forwarded-For")
    forged = {"x-forwarded-for": "9.9.9.9, 3.3.3.3"}
    assert limits.admit(forged, "proxy") == "3.3.3.3"
    assert limits.admit({}, "proxy") == "proxy"
    # Without a proxy the header is only something that the client wrote.
    assert Limits(per_minute=1).admit(forged, "4.4.4.4") == "4.4.4.4"


def test_answers_have_a_longest_length():
    limits = Limits(most_tokens=100)

    def shorten(**body: object) -> dict:
        return json.loads(limits.shorten(body, json.dumps(body).encode() + b"\n"))

    assert shorten(prompt="x") == {"prompt": "x", "max_tokens": 100}
    assert shorten(prompt="x", max_tokens=None)["max_tokens"] == 100
    assert shorten(prompt="x", max_tokens=5) == {"prompt": "x", "max_tokens": 5}
    assert shorten(prompt="x", max_tokens=100)["max_tokens"] == 100
    for name in ("max_tokens", "max_completion_tokens"):
        with pytest.raises(Refused, match="at most 100"):
            shorten(prompt="x", **{name: 101})
    assert Limits().shorten({}, b"as it is") == b"as it is"
    limits = Limits(most_tokens=1000)
    assert shorten(prompt="x")["max_tokens"] == 256  # what the server would have taken


def test_a_header_that_is_there_twice_counts_as_the_proxy_wrote_it():
    """A visitor can send the header too. The proxy adds its own behind that one."""

    async def head(data: bytes) -> dict:
        reader = asyncio.StreamReader()
        reader.feed_data(data)
        return (await read_head(reader))[1]

    limits = Limits(per_minute=1, burst=1, client_header="X-Forwarded-For")
    for i in range(2):
        lines = f"x-forwarded-for: 6.6.6.{i}\r\nX-Forwarded-For: 1.2.3.4"
        headers = asyncio.run(head(f"POST / HTTP/1.1\r\n{lines}\r\n\r\n".encode()))
        if i:
            with pytest.raises(Refused, match="slow down"):
                limits.admit(headers, "10.0.0.1")
        else:
            assert limits.admit(headers, "10.0.0.1") == "1.2.3.4"
