# When servers die, freeze or restart

A long answer takes a minute, so a server that fails always fails in the middle of something. The
router ([`router.py`](../src/flux/router.py)) makes sure that clients do not notice:

| What happens to a server | How the router learns of it | What happens to its half-sent answers |
|---|---|---|
| It dies | The connections close | Another server goes on after the last token that the client has |
| It freezes, or its network does | Three health checks in a row get no answer | The same, after about ten seconds |
| It is asked to end (SIGTERM) | `/health` says so for three seconds | It finishes them itself, and gets no new ones |
| It refuses a request | The status is 4xx | The refusal is the answer. No other server is asked |
| It fails at a request | The status is 5xx | One other server may try. If that one fails too, the request is at fault |

**Going on instead of starting again.** Servers tell the router which tokens are behind every piece
of text, in a comment that clients do not see. The next server gets them as the beginning of its
answer. Writing the answer again with the same seed is not enough: in float16 the rounding depends
on the other requests in the batch, and of 36 half-sent answers only 8 came out the same
([`crash.py`](../bench/crash.py)). With the tokens, all 36 were completed.

**Too many requests** are a failure too, only a slower one. Without a limit each waits behind all
before it, until everybody waits too long. With `--most-each 64` a server gets at most 64 at a time.
When all are full, the router answers with status 429 and `Retry-After` right away. An answer that
has begun is never turned away, even if its server dies and the others are full. Twice as many
requests as an M1 can serve, with Qwen2.5-0.5B and at most 16 at a time
([`overload.py`](../bench/overload.py)):

| 218 requests in 30 seconds | No limit | `--most-each 16` |
|---|---|---|
| Median time to the first token | 11.4 s | 0.09 s |
| First token within 2 s | 29 | **151** |
| Turned away, after 2 ms | 0 | 67 |

## A test that breaks things on purpose

[`soak.py`](../bench/soak.py) runs three servers behind the router. Twelve clients send random
mixes of everything the API offers: streams, chats, schemas, tool calls, adapters, stop texts,
probabilities. One in ten hangs up early, and one in ten sends nonsense. Every few seconds a random
server is killed with `kill -9`, frozen, or restarted.

Afterwards every single answer is compared with the one from a server that nobody disturbed.

| Five minutes on an M1, an accident every three seconds | |
|---|---|
| Servers killed, restarted, frozen | 35, 19, 3 |
| Attempts that a server did not finish, taken over by another one | 172 |
| Answers | 24,414 |
| **Answers lost or different** | **0** |

A shorter version runs on Linux with every push ([numbers](../results/m1_soak.json)).

**An earlier run in float32 found 3 different answers among 14,551.** All three had `top_p` 0.8,
which cuts off the unlikely tokens. In each case two tokens stood exactly at the cut, less than
0.000007 apart, and rounding decided which one stayed. That moves the draw for all tokens between
them. With the two swapped, the same draw gives exactly the other answer. In two of the three it was
the undisturbed server that differed from the request served alone. So nothing was lost or mixed up,
but a judge must not tip like that, and the test now computes in float64.

That the test can fail was checked too. With a planted bug, a router that gives up after the first
failure, half a minute was enough for 25 wrong answers.

## The same over a real network

The tests above kill processes on one machine. There the operating system closes the connections of
the dead, so the router hears about it at once. [`compose.yaml`](../compose.yaml) runs the router
and two servers in containers, each with a network of its own, where a server can also just go
silent. [`containers.py`](../bench/containers.py) breaks one of them after a quarter of an answer,
on a machine of GitHub, with every push:

| What happens to the server | Longest pause in the answer | Who writes the rest |
|---|---|---|
| It is killed | 0.15 s | The other one |
| Its network is unplugged | 3.0 s | The other one |
| It is frozen | 8.9 s | The other one |
| It is asked to restart | 0.03 s | It does so itself, and restarts afterwards |

Usually 0.025 s pass from one piece of text to the next. Each answer was the same as the undisturbed
one, word for word. This is one run with SmolLM2-135M on the CPU and one client
([numbers](../results/ci_containers.json)). A frozen server takes longest, because it still has an
address and accepts connections, so only three missed health checks give it away.

The first run found a bug before anything was broken on purpose: the server did not start. The image
installs what a new user gets, and that was version 1.0 of `tokenizers`, which no longer has the
functions that flux calls. The other tests install `transformers`, which keeps the older version.

## One router for many servers

The first router had a thread for every connection. A load test showed where that ends
([`router_load.py`](../bench/router_load.py)). Its workers are stand-ins that send a token every 30
ms, so that only the router is measured, on the M1 that also runs the clients and the workers:

| Streams at once | Router | Delay of an event, median | 99th percentile | CPU time per event | Refused connections |
|---|---|---|---|---|---|
| 400 | threads | 0.7 ms | 8 ms | 72 µs | 0 |
| | event loop | 1.9 ms | 5 ms | 39 µs | 0 |
| 800 | threads | 3 ms | 463 to 685 ms | 115 to 131 µs | 0 |
| | **event loop** | 3 to 4 ms | **11 to 18 ms** | **28 to 29 µs** | 0 |
| 1,600 | threads | 230 ms | 1,418 ms | 170 µs | 2,494, for 863 answers |
| | **event loop** | 21 ms | 111 ms | 25 µs | **0**, for 1,600 answers |

800 streams were run three times, and once the router with threads gave only 793 of the 800 answers
([numbers](../results/m1_router_load.json)). Without a router the 99th percentile is about 2 ms.

Most connections only wait for the next token, which is what one thread with an event loop is good
at. It also reads less: what a server reports about its tokens is only parsed if the server fails.
The routing itself did not change, nor did the tests that describe how the router has to behave.

At 1,600 streams the machine is full, so the delay there says more about the M1 than about the
router. A T4 serves about 64 streams at this pace, so 400 are the work of six GPUs.

**A review then looked only for ways to break it,** and found ten that the tests had missed. A
server that was asked to end stopped answering `/health` while it finished its last answers, so
after eleven seconds the router took it for frozen and cut them off. One malformed option made two
servers in a row close the connection, and the router marked both as down. When the router ran out
of open files, it blamed the servers. Each of them now has a test that fails on the old code
([`test_routing.py`](../tests/test_routing.py), [`test_server.py`](../tests/test_server.py)).

## When the router itself dies

Everything above goes through one process, and the connections of all clients end with it. With
`--keep` there are two ([`keeper.py`](../src/flux/keeper.py)). The **keeper** accepts the clients and
holds a copy of every connection, and the **router** does everything else. A connection ends when the
last process that has it closes it, so a dead router closes none. The keeper starts another one,
which has no model to load, and hands it the copies.

The hard part is to know what each client has, to the byte. One byte too few and the text has a
hole, one too many and it repeats itself. So the router writes down what it is about to do before it
does it, in memory that belongs to the system and not to the process. The system in turn counts the
bytes that it was given for a connection. What was written down and not counted was never sent, and
goes first. Then a server writes the rest, as when another server dies.

Killed with `kill -9` three times while 400 clients read, in three runs on a machine of GitHub:

| 400 answers in each run | One process | With `--keep` |
|---|---|---|
| **Arrived whole** | 0, 0, 0 | **400, 400, 400** |
| Longest pause in an answer, median | | 0.41 to 0.44 s |
| The same for the unluckiest client | | 1.0 to 1.3 s |
| CPU time per event, while nobody dies | 63 µs | 88 µs |

The test that breaks things on purpose can kill the router as well. In two minutes it did so 23
times, and killed 19 servers, restarted 7 and froze one. Of 6,999 answers, none was lost or different
([numbers](../results/ci_keeper.json)). Both run with every push.

[Another test](../tests/test_keeper.py) does not wait for an unlucky moment. It records one request,
then lets a router die after every single step, and in the middle of every step, and compares what
the client gets byte for byte. It found a bug that killing at random had not: if only the last bytes
of an answer were missing, the next router could hang up before it sent them.

- **A request that kills routers** does so four times and is then dropped, together with the others
  that were there every time. Otherwise it would take down every router to come.
- **If the keeper dies,** the router finishes what it has and makes room. Clients lose nothing, but
  somebody has to start both again. If the keeper is frozen, so is the router after a while.
- **Limits for each client** start from zero in the next router.
- It needs Linux or macOS, and tries at the start whether the system counts right. On macOS, a client
  that reads nothing for 2 seconds just then loses its answer, because macOS only knows the number
  when everything has arrived.

## What is not covered

- A router that is frozen, or a machine that fails with the keeper on it.
- A token counts as sent once the operating system has it. If the router's machine fails, some may
  be lost.
- The router knows keys and limits for each client ([`limits.py`](../src/flux/limits.py)), but no
  encryption. That is left to what stands in front of it.
