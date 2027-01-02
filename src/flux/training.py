"""Trains a LoRA adapter on the weights that flux serves, with reinforcement learning (GRPO).

One round has three parts, all on the same GPU and on one copy of the model:

    write     the engine answers each question several times with the newest adapter
    judge     a function gives every answer a reward
    learn     answers that did better than the others to the same question become likelier

The engine and the trainer compute the same function in two ways. The engine packs tokens of many
requests into a step and reads older ones from the KV cache. The trainer needs gradients, so it runs
whole answers through `Policy.logprobs`. If the two disagreed, the trainer would correct a model
that never wrote the answers, so `Report.mismatch` says by how much they do.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from .adapters import PARTS, Adapter, Bank, shapes
from .engine import Engine
from .executor import TorchExecutor
from .kv_cache import KVCache
from .model import Model, rope
from .passes import rotate
from .quantized import FourBit
from .scheduler import Request, SchedulerConfig

LOGITS_AT_ONCE = 1024
"""Rows of logits that exist at the same time. In float32 they take 0.6 GB for Qwen2.5."""


class Policy:
    """A model whose weights stay as they are, and an adapter that learns."""

    def __init__(self, model: Model, rank: int = 16, alpha: float = 32.0, seed: int = 0) -> None:
        if model.config.gpus > 1 or any(isinstance(w, FourBit) for w in model.w.values()):
            raise ValueError("only a model in 16 or 32 bits on one GPU can be trained")
        self.model, self.rank, self.alpha, self.scale = model, rank, alpha, alpha / rank
        self.a: dict[str, Tensor] = {}
        self.b: dict[str, Tensor] = {}
        generator = torch.Generator().manual_seed(seed)
        for name, (inputs, outputs) in shapes(model.config).items():
            rows = (model.config.num_layers, len(outputs) * rank)
            # As in PEFT: small random numbers on one side and zeros on the other, so that the
            # first answers are those of the model as it was.
            a = (2 * torch.rand(*rows, inputs, generator=generator) - 1) / math.sqrt(inputs)
            b = torch.zeros(*rows, sum(outputs))
            self.a[name] = a.to(model.device).requires_grad_()
            self.b[name] = b.to(model.device).requires_grad_()
            # Products that share an input are joined, but each part has an adapter of its own.
            own = torch.block_diag(*(torch.ones(rank, n) for n in outputs)).to(model.device)
            self.b[name].register_hook(lambda gradient, own=own: gradient * own)

    @property
    def parameters(self) -> list[Tensor]:
        return [*self.a.values(), *self.b.values()]

    def _product(self, name: str, layer: int, x: Tensor, weight: Tensor, bias=None) -> Tensor:
        """The change is computed in float32, and only the sum is rounded to what the model has."""
        z = F.linear(x.float(), self.a[name][layer])
        change = F.linear(z, self.b[name][layer].T) * self.scale
        return F.linear(x, weight, bias) + change.to(x.dtype)

    def _layer(self, i: int, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        """[texts, tokens, hidden]. What `Model.layer` does, but without a cache."""
        m, c, p = self.model, self.model.config, f"model.layers.{i}."
        texts, tokens, _ = x.shape
        h = m.norm(x, p + "input_layernorm.weight")
        heads = self._product("qkv", i, h, m.qkv[i], m.qkv_bias[i])
        heads = heads.view(texts, tokens, -1, c.head_dim)
        qk, v = heads.split([c.num_heads + c.num_kv_heads, c.num_kv_heads], dim=2)
        if c.qk_norm:
            qk = F.rms_norm(qk, (c.head_dim,), None, c.rms_norm_eps) * m.qk_scale[i]
        q, k = rotate(qk, cos, sin).split([c.num_heads, c.num_kv_heads], dim=2)
        k, v = (y.repeat_interleave(c.queries_per_kv_head, dim=2) for y in (k, v))
        q, k, v = (y.transpose(1, 2) for y in (q, k, v))
        # Texts are filled up at the end, and no token looks ahead, so nobody sees the filling.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(texts, tokens, -1)
        x = x + self._product("o", i, y, m.w[p + "self_attn.o_proj.weight"])
        h = m.norm(x, p + "post_attention_layernorm.weight")
        gate, up = self._product("gate_up", i, h, m.gate_up[i]).chunk(2, dim=-1)
        return x + self._product("down", i, F.silu(gate) * up, m.w[p + "mlp.down_proj.weight"])

    def logprobs(self, texts: Sequence[tuple[Sequence[int], Sequence[int]]]) -> Tensor:
        """For pairs of a prompt and an answer, the logarithm of the probability of every token of
        the answers, one after the other."""
        m = self.model
        longest = max(len(prompt) + len(answer) for prompt, answer in texts) - 1
        tokens = np.zeros((len(texts), longest), dtype=np.int64)
        places, following = [], []
        for row, (prompt, answer) in enumerate(texts):
            whole = [*prompt, *answer]
            tokens[row, : len(whole) - 1] = whole[:-1]  # nothing comes after the last one
            first = row * longest + len(prompt) - 1
            places += range(first, first + len(answer))
            following += answer
        to = {"device": m.device}
        x = m.embed[torch.tensor(tokens, **to)]
        cos, sin = rope(m.rope_speeds, torch.arange(longest, **to), m.dtype)
        for i in range(m.config.num_layers):
            # Keeping what every layer computed would take 24 times the memory for Qwen2.5-0.5B.
            # So each is computed again when its gradient is needed.
            x = checkpoint(self._layer, i, x, cos, sin, use_reentrant=False)
        x = m.norm(x.flatten(0, 1)[torch.tensor(places, **to)], "model.norm.weight")
        parts = zip(
            x.split(LOGITS_AT_ONCE),
            torch.tensor(following, **to).split(LOGITS_AT_ONCE),
            strict=True,
        )
        return torch.cat([checkpoint(self._chosen, *p, use_reentrant=False) for p in parts])

    def _chosen(self, x: Tensor, following: Tensor) -> Tensor:
        logits = F.linear(x, self.model.head).float()
        return -F.cross_entropy(logits, following, reduction="none")

    @torch.no_grad()
    def adapter(self) -> Adapter:
        """A copy of what was learned so far, for the engine."""
        dtype = self.model.dtype
        adapter = Adapter(self.model.config, self.rank, dtype)
        adapter.a = {name: a.detach().to(dtype, copy=True) for name, a in self.a.items()}
        adapter.b = {name: (b.detach() * self.scale).to(dtype) for name, b in self.b.items()}
        return adapter

    @torch.no_grad()
    def save(self, path: str | Path, base: str = "") -> None:
        """In the format of Hugging Face's PEFT, so that other programs can use it, too."""
        from safetensors.torch import save_file

        tensors, r = {}, self.rank
        for name, (_, outputs) in shapes(self.model.config).items():
            ends = np.cumsum(outputs).tolist()
            for part, (module, size, end) in enumerate(
                zip(PARTS[name], outputs, ends, strict=True)
            ):
                rows = slice(part * r, (part + 1) * r)
                for layer in range(self.model.config.num_layers):
                    start = f"base_model.model.model.layers.{layer}.{module}.lora_"
                    b = self.b[name][layer, rows, end - size : end].T
                    tensors[start + "A.weight"] = self.a[name][layer, rows].cpu().contiguous()
                    tensors[start + "B.weight"] = b.cpu().contiguous()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        save_file(tensors, path / "adapter_model.safetensors")
        modules = [m.split(".")[1] for some in PARTS.values() for m in some]
        raw = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": base,
            "r": r,
            "lora_alpha": self.alpha,
            "target_modules": modules,
            "bias": "none",
        }
        (path / "adapter_config.json").write_text(json.dumps(raw, indent=1))


@dataclass(frozen=True)
class Answer:
    question: int  # its place in the list of prompts
    tokens: list[int]
    ended: bool  # by itself, and not because it got too long
    logprobs: list[float] | None  # as the engine saw them, if it was asked


class Writer:
    """The engine, answering with an adapter that changes between rounds.

    Every version of the adapter gets a name of its own. The prefix cache only shares entries
    between requests with the same name, so what an older version computed is never read again. It
    needs no clearing: nobody asks for the old entries, so they are the first to be overwritten.
    """

    def __init__(
        self,
        model: Model,
        kv_tokens: int = 131_072,
        most_at_once: int = 256,
        step_tokens: int = 1024,
        block_size: int = 16,
    ) -> None:
        self.model = model
        blocks = kv_tokens // block_size
        self.executor = TorchExecutor(model, blocks, block_size)
        settings = SchedulerConfig(
            max_running=most_at_once, max_step_tokens=step_tokens, max_adapters=1
        )
        self.engine = Engine(self.executor, KVCache(blocks, block_size), settings)
        self.version, self.name, self._next_id = 0, None, 0

    def use(self, adapter: Adapter) -> None:
        """Answer with this adapter from now on. Nobody may be waiting for an answer."""
        if self.engine.has_work:
            raise RuntimeError("the engine still answers with the adapter before this one")
        self.version += 1
        self.name = f"version {self.version}"
        worker = self.executor.worker
        if worker.bank is None:
            worker.bank = Bank(
                self.model.config, {self.name: adapter}, slots=1, like=self.model.embed
            )
        else:
            worker.bank.replace({self.name: adapter})

    def write(
        self,
        prompts: Sequence[list[int]],
        times: int = 1,
        most_tokens: int = 512,
        stop_tokens: frozenset[int] = frozenset(),
        temperature: float = 1.0,
        seed: int = 0,
        report: int = 0,
    ) -> list[Answer]:
        """`times` answers to each prompt, in the order of the prompts. The engine also reports the
        probabilities of the first `report` answers."""
        requests = {}
        # The first answers to all questions come before the second ones. By then the prompts are
        # in the cache, and nobody computes them again.
        for n in range(times):
            for question, prompt in enumerate(prompts):
                place = question * times + n
                request = Request(
                    self._next_id,
                    prompt,
                    most_tokens,
                    arrival=0.0,
                    stop_tokens=stop_tokens,
                    temperature=temperature,
                    seed=seed * 1_000_003 + place,
                    adapter=self.name,
                    alternatives=0 if place < report else None,
                )
                self._next_id += 1
                requests[place] = request
        self.executor.restart_clock()
        self.engine._last_end = 0.0
        self.engine.run(requests.values())
        answers = []
        for place in range(len(requests)):
            r = requests[place]
            n, output = len(r.prompt), r.output
            likely = None
            if r.alternatives is not None:
                likely = [r.likely[n + i].logprob for i in range(len(output))]
            answers.append(Answer(place // times, output, output[-1] in stop_tokens, likely))
        return answers


def advantages(rewards: Sequence[float], times: int) -> Tensor:
    """How much better each answer was than the others to the same question, in units of how much
    they differ. Zero if all were equally good, because then there is nothing to learn."""
    groups = torch.tensor(rewards, dtype=torch.float32).view(-1, times)
    spread = groups.std(dim=1, correction=0, keepdim=True)
    better = groups - groups.mean(dim=1, keepdim=True)
    # Equal rewards such as 0.1 can still be a rounding error away from their mean.
    return torch.where(spread > 1e-5, better / spread.clamp(min=1e-5), 0.0).flatten()


def portions(lengths: Sequence[int], most: int) -> Iterator[list[int]]:
    """Texts of similar length together, so that at most `most` tokens with their filling go through
    the model at once. A text that is longer than that goes alone."""
    some: list[int] = []
    for i in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        if some and (len(some) + 1) * lengths[some[0]] > most:
            yield some
            some = []
        some.append(i)
    if some:
        yield some


@dataclass(frozen=True)
class Report:
    """What one round did."""

    reward: float
    answers_used: int  # those of questions on which the answers differed in how good they were
    tokens: int  # written
    ended: float  # the share of answers that ended by themselves
    mismatch: float | None
    """The mean absolute difference between the logarithms of the probabilities that the engine and
    the trainer gave to the same tokens."""
    gradient: float | None  # its length before it was cut, or None if it was unusable


class Trainer:
    """GRPO (arXiv 2402.03300) with one update per round.

    The ratio of new to old probabilities, which GRPO limits, is always 1 in the first update after
    writing. With a single one, nothing is left of the limit, and the loss is the mean of
    -advantage * log p over the tokens of all answers.
    """

    def __init__(
        self,
        policy: Policy,
        writer: Writer,
        learning_rate: float = 1e-4,
        longest_step: float = 1.0,
        tokens_at_once: int = 16_384,
    ) -> None:
        self.policy, self.writer = policy, writer
        self.longest_step, self.tokens_at_once = longest_step, tokens_at_once
        self.optimizer = torch.optim.AdamW(policy.parameters, lr=learning_rate, weight_decay=0.0)
        # Small gradients become zero in float16. So the loss is multiplied by a large number, and
        # the gradients, which are float32 in the end, are divided by it.
        half, kind = policy.model.dtype == torch.float16, policy.model.device.type
        self.scaler = torch.amp.GradScaler(kind, init_scale=2.0**12, enabled=half)
        writer.use(policy.adapter())

    def learn(
        self, prompts: Sequence[list[int]], answers: Sequence[Answer], rewards: Sequence[float]
    ) -> Report:
        """One update of the adapter, which the writer uses from then on."""
        if len(answers) % len(prompts):
            raise ValueError("every question needs the same number of answers")
        better = advantages(rewards, len(answers) // len(prompts))
        used = [i for i, x in enumerate(better.tolist()) if x or answers[i].logprobs]
        learned = [i for i in used if better[i]]
        count = sum(len(answers[i].tokens) for i in learned)
        texts = [(prompts[answers[i].question], answers[i].tokens) for i in used]
        apart, compared = 0.0, 0
        for some in portions([len(p) + len(a) for p, a in texts], self.tokens_at_once):
            logprobs = self.policy.logprobs([texts[i] for i in some])
            sizes = [len(texts[i][1]) for i in some]
            loss = 0.0
            for i, mine in zip(some, logprobs.split(sizes), strict=True):
                loss = loss - better[used[i]].item() * mine.sum()
                if (theirs := answers[used[i]].logprobs) is not None:
                    difference = mine.detach() - torch.tensor(theirs, device=mine.device)
                    apart += difference.abs().sum().item()
                    compared += len(theirs)
            if count:
                self.scaler.scale(loss / count).backward()
        return Report(
            reward=float(np.mean(rewards)),
            answers_used=len(learned),
            tokens=sum(len(a.tokens) for a in answers),
            ended=float(np.mean([a.ended for a in answers])),
            mismatch=apart / compared if compared else None,
            gradient=self._update() if count else None,
        )

    def _update(self) -> float | None:
        self.scaler.unscale_(self.optimizer)
        length = torch.nn.utils.clip_grad_norm_(self.policy.parameters, self.longest_step).item()
        self.scaler.step(self.optimizer)  # not if a gradient was too large for float16
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        if not math.isfinite(length):
            return None
        self.writer.use(self.policy.adapter())
        return length


def train(
    trainer: Trainer,
    questions: Callable[[int], tuple[Sequence[list[int]], Callable[[int, list[int]], float]]],
    rounds: int,
    times: int = 8,
    after: Callable[[int, Report], None] = lambda *_: None,
    **writing,
) -> None:
    """`questions(n)` gives the prompts of round n and what judges an answer, given the place of its
    question and its tokens."""
    for n in range(rounds):
        prompts, judge = questions(n)
        answers = trainer.writer.write(prompts, times, seed=n, **writing)
        rewards = [judge(a.question, a.tokens) for a in answers]
        after(n, trainer.learn(prompts, answers, rewards))
