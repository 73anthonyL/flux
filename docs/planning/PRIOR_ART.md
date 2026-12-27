# Prior art

Checked 2026-12-26 against paper text and repositories. Results are the authors'
own and not comparable across rows. Limits are our reading unless marked
*stated*. Many sources are preprints.

**Bottom line.** Every planned component exists, including "predict step time,
measure, explain the error". What is left is a careful measurement on hardware
the literature mostly skips.

## 1. Foundations

| System | Problem and mechanism | Evaluated on | Reported result | Limits and what is open |
|---|---|---|---|---|
| [Orca](https://www.usenix.org/system/files/osdi22-yu.pdf) | Finished requests wait for the batch. Iteration-level scheduling, selective batching. | GPT up to 341B, A100-40GB, synthetic Poisson trace | 36.9x throughput vs FasterTransformer at equal latency | vLLM's authors [target KV fragmentation](https://arxiv.org/abs/2309.06180) in such systems |
| [vLLM](https://arxiv.org/abs/2309.06180) | KV fragmentation. Fixed-size blocks, block tables, sharing. | OPT 13B-175B, LLaMA-13B, A100, ShareGPT and Alpaca | 2-4x throughput vs FasterTransformer and Orca | Interference between long prefills and decodes |
| [SGLang](https://arxiv.org/abs/2312.07104) | Recomputed prefixes. Radix tree, LRU, cache-aware order. | 7B-70B, mostly A10G; agents, RAG, chat | Up to 6.4x throughput | Cache-aware order can starve requests (*stated*) |
| [Sarathi-Serve](https://arxiv.org/abs/2403.02310) | Prefill stalls decodes. Chunked prefill under a token budget. | Mistral-7B to Falcon-180B, A100 and A40 | 2.6x capacity vs vLLM (Mistral-7B, one A100) | Dynamic token budget (*stated*) |
| [DistServe](https://arxiv.org/abs/2401.09670) | Phase interference. Prefill and decode on separate GPUs. | OPT 13B-175B, 32 A100s | 7.4x more requests or 12.6x tighter SLO | Needs several GPUs |

DistServe already modelled latency from FLOPs and memory accesses; its simulated
and real SLO attainment agree [within about 2 points](https://arxiv.org/pdf/2401.09670).

[Niyama](https://arxiv.org/abs/2503.22562) adapts chunk lengths to latency targets and moves
requests that would miss theirs back under overload. flux does the second for one target.

[Preble](https://arxiv.org/abs/2407.00023) spreads prompts over several GPUs by weighing cached
prefixes against load, and [Mooncake](https://arxiv.org/abs/2407.00079) does so for separate prefill
and decode clusters. flux's router is a small version of that idea, with an estimate of the caches.

The router's other parts are standard practice in web services: an event loop instead of a thread per
connection ([the C10K problem](http://www.kegel.com/c10k.html)), turning requests away under overload,
and breaking servers on purpose, as Netflix's
[Chaos Monkey](https://github.com/Netflix/chaosmonkey) does.

Schema output uses known ideas too: [Outlines](https://arxiv.org/abs/2307.09702) turned patterns
into token masks through an automaton, SGLang jumps ahead where only one text is possible, and
[XGrammar](https://arxiv.org/abs/2411.15100) and
[llguidance](https://github.com/guidance-ai/llguidance) are the engines in common use.
[JSONSchemaBench](https://arxiv.org/abs/2501.10868) compares them. XGrammar's
structural tags also let the output be free until a trigger, as flux does for tool calls.

## 2. Simulators and performance models

| System | How step time is predicted | Validated on | Reported error | Limits and what is open |
|---|---|---|---|---|
| [Vidur](https://arxiv.org/abs/2405.05465) (MLSys'24) | Operator profiling plus random forest | 7B-72B, A100 | <9% latency; [up to 12.65%](https://arxiv.org/pdf/2405.05465) for 7B near capacity | Blames CPU overhead on small models (*stated*) |
| [ServeCast](https://arxiv.org/abs/2611.37708) (Nov 2026) | **Analytic terms plus three fitted coefficients** | **Single GPU, 1.3B-8B incl. Qwen2.5-3B**; A100, H100, RTX 3090 Ti | MAPE 6.4% throughput, 11.9% TTFT, 7.5% TPOT | [Worst on the consumer GPU](https://arxiv.org/pdf/2611.37708) |
| [BLIS](https://arxiv.org/abs/2610.14255) (Oct 2026) | **Roofline terms plus learned scaling and overhead** | 8B-141B; H100, A100, L40S | 6.7% median E2E | [25% on long decodes](https://arxiv.org/pdf/2610.14255); errors compound (*stated*) |
| [KernelSight-LM](https://arxiv.org/abs/2606.28565) | Per-kernel roofline, learned efficiency, host overhead | 0.5B-70B; GB200 target | Median 14.3% TTFT, 6.2% TPOT with target data | [Omits oldest, lowest-end GPUs](https://arxiv.org/pdf/2606.28565) (*stated*) |
| [LLM-Emu](https://arxiv.org/abs/2605.00616) | **Real vLLM scheduler; only the GPU forward pass is replaced** | Qwen3-8B/14B and others; RTX 8000, A40 | TPOT ≤4.8%, E2E ≤5.3%, TTFT ≤10.4% | Samples profiles, so does not explain time |
| [Revati](https://arxiv.org/abs/2601.00397) | Real vLLM/SGLang code, virtual time jumps | Several models | <5% | Needs kernel-duration predictions |
| [ROSS](https://arxiv.org/abs/2611.34978) | Native scheduler modules plus stage-wise regression | Up to 671B; H200, B200 | <6% median E2E, TPOT | Datacenter GPUs only |
| [PACE](https://arxiv.org/pdf/2605.06914) | Three-parameter linear fit: tokens, total context | Qwen3-32B, 8x A100 | 1.8% on its profiling grid | May degrade at extreme batch sizes (*stated*) |

[LIFE](https://arxiv.org/abs/2508.00904) forecasts from hardware specs alone.
Reported errors: [LLMServingSim](https://arxiv.org/abs/2408.05499) <14.7%,
[LLMCompass](https://arxiv.org/abs/2312.03134) 4.1%,
[Frontier](https://arxiv.org/abs/2605.21312) 6.4%,
[TokenSim](https://arxiv.org/abs/2503.08415) <1%.
[NeuSight](https://arxiv.org/pdf/2407.13853) lists the T4 among its GPUs.

- **A pure roofline misses badly, for known reasons.** One H100 study reports
  [57% prefill and 40% decode MAPE](https://arxiv.org/pdf/2611.28760), blaming
  peak-throughput assumptions and fixed per-step costs at small batches.
- **Explaining the error is done too.** KernelSight-LM separates host from kernel
  time; ServeCast ablates its correction terms.
- **Sharing one scheduler across real and simulated runs is known practice.** In
  ROSS, a mismatched preemption policy changed
  [1,250 of 2,020 iterations](https://arxiv.org/pdf/2611.34978).
- **Testing policies in simulation first is done.** Two BLIS policies were
  [merged into llm-d](https://arxiv.org/abs/2610.14255).
- **Possible gap: the T4, not the model size.** Of the section 2 papers, only
  NeuSight names the T4 as a tested GPU. LLM-Emu's RTX 8000 is also
  [Turing](https://en.wikipedia.org/wiki/Quadro). KernelSight-LM and ServeCast
  already cover models near 1.5B. We found no T4 serving-step study, in a brief
  search.

## 3. Agent-aware serving

| System | Problem and mechanism | Evaluated on | Reported result | Limits and what is open |
|---|---|---|---|---|
| [InferCept](https://arxiv.org/abs/2402.01869) | Tool calls discard KV. Picks preserve, swap or discard by memory waste. | 6B-70B, A100, six tool types | 1.6-2x throughput | Other scheduling policies (*stated*) |
| [Parrot](https://arxiv.org/abs/2405.19888) | API hides app structure. Semantic Variables expose the dataflow. | LLaMA 7B/13B; A100, A6000 | [Up to 11.7x](https://arxiv.org/pdf/2405.19888) speedup | Dynamic applications (*stated*) |
| [Continuum](https://arxiv.org/abs/2511.02230) | Eviction during tool calls. KV time-to-live from reload cost and queueing. | SWE-Bench, BFCL; 8B-355B; A100, H100, B200 | Over 8x mean job time (abstract); [1.12-3.66x](https://arxiv.org/pdf/2511.02230) on main setups | Depends on tool-time estimates |
| [KVFlow](https://arxiv.org/abs/2507.07400) | LRU evicts too early. Steps-to-execution eviction, prefetch. | Mostly synthetic; A10G, H100 | 1.83x single, 2.19x concurrent | Needs the workflow graph |
| [Autellix](https://arxiv.org/abs/2502.13965) | Head-of-line blocking. Priority from a program's past service. | 8B-180B, A100 | 4-15x program throughput | No eviction policy |
| [SAGA](https://arxiv.org/abs/2605.00528) | Per-call scheduling. Workflow is the schedulable unit. | Llama-3-70B, 64 A100s | 1.64x task time; about 30% lower peak throughput | [One model only](https://arxiv.org/pdf/2605.00528) (*stated*) |
| [CacheWise](https://arxiv.org/abs/2606.16824) | Coding agents thrash KV. Prefix-aware scheduling, predicted reuse. | Qwen2.5-Coder-32B, [2x H200](https://arxiv.org/pdf/2606.16824) | Up to 3.5x session time | One model, one server |
| [TokenCake](https://arxiv.org/abs/2510.18586) | Idle KV and contention. Offload during calls, reserved memory. | Qwen2.5 14B-72B, A100, H20 | Up to 47.06% lower latency | Larger clusters (*stated*) |

**Eviction is a poor place to compete.** Over 20 billion production tokens and 14
policies, one study found [LRU surprisingly robust](https://arxiv.org/abs/2609.28870).

Upstream status on 2026-12-26:

| Item | Status |
|---|---|
| [vLLM #52113](https://github.com/vllm-project/vllm/issues/52113), session-aware KV hints | Open RFC, active today. [PR #63904](https://github.com/vllm-project/vllm/pull/63904) open, unmerged. |
| [SGLang #24656](https://github.com/sgl-project/sglang/issues/24656), agent-aware KV phase 1 | Closed 2026-11-21 by the inactivity bot. [PR #24993](https://github.com/sgl-project/sglang/pull/24993) open, unmerged. |
| [SGLang #45189](https://github.com/sgl-project/sglang/issues/45189), session-aware orchestration | Open RFC. PRs [#54180](https://github.com/sgl-project/sglang/pull/54180) and [#54181](https://github.com/sgl-project/sglang/pull/54181) open, unmerged. |

## 4. Small engines a reviewer will compare us to

| Engine | Includes | Leaves out |
|---|---|---|
| [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) (~1,200 lines, ~17k stars) | Hashed, ref-counted blocks; prefix caching; preemption; limited chunked prefill; CUDA graphs | HTTP server, tests, simulator, mixed prefill/decode steps. Qwen3 only. |
| [mini-sglang](https://github.com/sgl-project/mini-sglang) (~5,000 lines) | Radix cache with eviction, chunked prefill, overlap scheduling, server, scheduler tests, Qwen2.5 | Simulator, mixed steps, preemption (reserves full output length). |
| [tiny-llm](https://github.com/skyzh/tiny-llm) | Course on Apple silicon: continuous batching, chunked prefill, paged KV | CUDA; no eviction or simulator chapter found |
| [tiny-vllm](https://github.com/jmaczan/tiny-vllm) | C++/CUDA course: continuous batching, PagedAttention | No prefix caching or preemption found |
| [PicoLM](https://github.com/YangXu1990uiuc/PicoLM) | Hand-written CUDA kernels, one generation loop | Serving, by design |

**Overlap is close to total.** nano-vllm's `block_manager.py` (120 lines) and
`scheduler.py` (92 lines) cover our allocator, prefix cache and most of our
scheduler. Neither it nor mini-sglang has a simulated executor, but LLM-Emu and
Revati do that for full engines.

**T4 constraint.** nano-vllm imports `flash_attn`, whose main repository
[sends T4 users to a separate port](https://github.com/Dao-AILab/flash-attention),
so it probably will not run unmodified on Kaggle (untested). vLLM
[still lists the T4](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html),
at its minimum compute capability (7.5), so it remains the baseline.

## 5. Attention that reads KV blocks in place

This is what flux's Metal and CUDA kernels do. It is an established technique.

| System | What it does |
|---|---|
| [vLLM paper](https://arxiv.org/pdf/2309.06180) (2023) | Adapted an attention kernel to follow the block table and attend in one pass (*stated*) |
| [FlashInfer](https://arxiv.org/pdf/2501.01005) (MLSys'25) | Treats a page table as a block-sparse matrix; tiled kernels for tensor cores |
| [vllm-metal](https://docs.vllm.ai/projects/vllm-metal) | A paged Metal kernel ported from vLLM's Triton kernel, on Apple GPUs |

[vAttention](https://arxiv.org/pdf/2405.04437) argues the other side: keep the cache contiguous in
virtual memory, because block tables slow the kernel down. It cites a 20-26% slowdown from the
vLLM paper. Our comparison is against copying the blocks first, not against contiguous memory, so
it does not answer that argument.

flux's version is narrower than all of these: decode only, one new token per request, no tensor
cores. That narrowness is why it is short enough to explain line by line.

## 6. What we may and may not claim

| Category | Item | Closest prior work |
|---|---|---|
| **Established technique.** Cite only. | Iteration-level batching; paged KV; prefix reuse; chunked prefill | Orca; vLLM; SGLang; Sarathi-Serve |
| **Established technique** | Analytic step-time model with fitted coefficients | ServeCast, BLIS |
| **Established technique** | One scheduler over real and simulated execution | LLM-Emu, Revati, ROSS |
| **Established technique** | Decode attention that follows the block table | vLLM, FlashInfer, vllm-metal |
| **Established technique** | 4-bit weights in groups of 32 with a scale and an offset; choosing them from calibration inputs | [GPTQ](https://arxiv.org/abs/2210.17323); [AWQ](https://arxiv.org/abs/2306.00978); llama.cpp; MLX, whose kernel masks bits instead of shifting them |
| **Established technique** | Many LoRA adapters in one batch | [S-LoRA](https://arxiv.org/abs/2311.03285), [Punica](https://arxiv.org/abs/2310.18547), and vLLM. The mask over all adapters in use is the simplest form; it computes products that their kernels skip |
| **Established technique** | Making a token's result independent of the batch | [Thinking Machines Lab](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), and `VLLM_BATCH_INVARIANT` in vLLM |
| **Established technique** | Dividing the heads and MLP channels of each layer over several GPUs | [Megatron-LM](https://arxiv.org/abs/1909.08053) |
| **Established technique** | Keeping evicted KV blocks in main memory and copying them back | [CachedAttention](https://arxiv.org/abs/2403.19708); [Mooncake](https://arxiv.org/abs/2407.00079); [LMCache](https://github.com/LMCache/LMCache) |
| **Educational reimplementation** | The allocator, prefix cache and scheduler | nano-vllm, mini-sglang |
| **Engineering improvement**, once measured | Mixed prefill/decode steps plus preemption in a small, tested engine | Sarathi-Serve, vLLM; nano-vllm and mini-sglang both lack mixed steps |
| **Engineering improvement** | A small engine that runs its real scheduler without a GPU | LLM-Emu, for vLLM |
| **Possible original contribution** (measurement) | Where step time goes for a 1.5B model on a T4, and which model terms fail there | ServeCast, KernelSight-LM |
| **Possible original contribution** (not verified) | Splitting error in two: replay the recorded batches (step-time error), then run freely (added schedule drift) | ROSS, BLIS |

**Do not say:** "novel", "first", "outperforms vLLM", or "new eviction policy".

**For a credible measurement:**

1. Commit predictions before the GPU run.
2. Compare three models: datasheet-only roofline, PACE-style linear fit, ours.
   If the linear fit wins, say so.
3. Report error by batch size and context length.
4. Run vLLM on the same T4.

## Not verified

- Peer-review status of the 2026 preprints.
- That no T4 serving-step study exists; blogs and theses were not searched.
- Whether any small engine runs on a Kaggle T4.
- How flux's kernels compare in speed with FlashInfer or vllm-metal. Neither was run here.
- Any reported number; we reproduced none.
