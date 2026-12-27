[flux](../README.md)

# More cached prompts than fit on the GPU

8 GB hold the KV entries of 280,000 tokens, and on real traffic most prompts are evicted before
somebody needs them again. With `--main-memory-gb 16` the server keeps evicted blocks in main memory
and copies them back when a prompt returns. Copying the entries of 1,000 tokens should take a T4
about 2.4 ms, at a guess of 12 GB/s. By the cost model, computing them takes 140 ms.

**In the simulator,** one T4 gets the traffic of Kimi's tool and agent service and of its chat
([Mooncake traces](https://arxiv.org/abs/2407.00079), changed as described [here](several_gpus.md)):

| | Tools: prompt tokens cached | Requests/s before 10% are slow | 95% of first tokens at 1.5/s | Chat: prompt tokens cached | 95% of first tokens at 1/s |
|---|---|---|---|---|---|
| GPU only, 8 GB | 35% | 0.91 | 4.4 s | 8% | 5.5 s |
| and 16 GB of main memory | 44% | 1.13 | 3.4 s | 21% | 4.4 s |
| and 64 GB of main memory | 49% | 1.21 | 3.0 s | 31% | 4.2 s |

The step that brings a block back is planned before it runs, so the copies are planned with it
([`kv_cache.py`](../src/flux/kv_cache.py)): first everything that is about to be overwritten goes out,
then what is needed comes in, and then the model runs. On an NVIDIA GPU all of that is queued in this
order and nobody waits for it. The tests follow which tokens every block and slot was written for,
under random load with a tiny cache, and compare the outputs of a real model.

**Not measured on a T4 yet.** A run is prepared and its
[prediction](../results/t4_main_memory_prediction.json) committed ([`main_memory.py`](../bench/main_memory.py)). On an M1,
where the GPU shares its memory with the CPU and this is only good for trying it out, prompts of 2,600
tokens that came back were answered in 0.5 s and not in 2.1 s.
[CachedAttention](https://arxiv.org/abs/2403.19708), Mooncake and
[LMCache](https://github.com/LMCache/LMCache) do this for larger systems, and also use disks.
