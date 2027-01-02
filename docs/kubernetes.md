[flux](../README.md)

# Upgrading and scaling on Kubernetes while answers are being written

An answer of a language model takes seconds to minutes, and a client reads it as it is written. So
replacing a server is harder than for a web page, where the old one is done after some milliseconds.
[`flux.yaml`](../deploy/kubernetes/flux.yaml) has three servers and two routers, and
[a test](../bench/kubernetes.py) changes all of them while clients read.

```bash
kind create cluster --config deploy/kubernetes/kind.yaml
docker build -t flux-infer . && kind load docker-image flux-infer
kubectl apply -f deploy/kubernetes/flux.yaml
python bench/kubernetes.py --out kubernetes.json
```

Eight clients read at all times, and each asks again as soon as it has its answer. What each answer
should be was written down before. A broken connection or a single other word counts as lost. On a
machine of GitHub, with Kubernetes 1.37 and SmolLM2-135M on CPUs:

| What happens | Takes | Answers | Moved to another process | Longest pause | Lost |
|---|---|---|---|---|---|
| Nothing | 20 s | 51 | 0 | 0.16 s | 0 |
| All servers are upgraded | 97 s | 207 | 0 | 0.18 s | 0 |
| Both routers are upgraded | 5 s | 16 | 0 | 0.16 s | 0 |
| From 3 servers to 1 | 33 s | 79 | 0 | 0.14 s | 0 |
| From 1 server to 4 | 83 s | 186 | 0 | 0.21 s | 0 |
| A server is killed | 6 s | 16 | 3 | 0.61 s | 0 |
| Both routers are killed | 6 s | 18 | 7 | 0.61 s | 0 |
| **Together** | | **581** | **10** | | **0** |

([numbers](../results/ci_kubernetes.json)). Killed means `kill -9` from outside the pod, while the
process writes. In the other rows nothing has to move, because whoever is asked to end finishes first.

**The first version of this test passed without testing that.** It also reported 0 lost answers, and
that no answer had ever moved. The reason was that it deleted the pod instead of killing the
process, and looked for the writer of an answer where only the demo puts it. Now it fails if nothing
moved in the last two rows.

## What it takes

**Servers have names.** They are a StatefulSet, so they are called `server-0.server`, `server-1.server`
and so on. The routers get a list of all names that could exist. One that does not exist looks like one
that is down, so adding servers is `kubectl scale` and nothing else.

**A server that is asked to end says so first.** For 3 seconds it still takes requests, while the
routers see in `/health` that it wants no more. Then it finishes what it has. Its name has to work until then, which
Kubernetes only allows with `publishNotReadyAddresses`.

**A router that is asked to end does not hear of it at once.** Kubernetes tells the router and the
network at the same time, so new clients still arrive for a moment. The router is told 5 seconds
later, and by then they go to the other one. Answers that are open may end.

**Kubernetes has to wait longer than flux does.** It kills a pod after
`terminationGracePeriodSeconds`, which starts before those 5 seconds.
[A test](../tests/test_kubernetes.py) adds the times up.

**New servers need a moment to be found.** A replaced server has another address, and the cluster's name
service may give out the old one for up to 30 seconds. Without `minReadySeconds`, all three servers could
be replaced before the routers find the first new one, and then nobody could answer.

## What is not covered

- **A pod or a machine that disappears with its router.** The router's
  [keeper](reliability.md#when-the-router-itself-dies) is in the same pod, so these clients have to ask
  again.
- **Adding servers by itself when there is much to do.** The routers report how many requests are
  unfinished, and a rule for that would be next.
- All of this ran on one machine with a small model on CPUs. With several machines, the volume with the
  model needs another kind of storage.
