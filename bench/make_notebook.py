"""Pack the project into one Kaggle notebook, so nothing has to be published to run it.

python bench/make_notebook.py                # writes kaggle/flux_t4.ipynb, the full run
python bench/make_notebook.py --only tune --out kernel.ipynb    # or capacity, flux, vllm
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INTRO = """# flux on a Tesla T4

Settings: **Accelerator GPU T4 x2**, **Internet on**. Add the model under *Add Input*:
`qwen-lm/qwen2.5`, Transformers, `1.5b-instruct` (without it, the notebook downloads the model
from Hugging Face). Use **Save & Run All** for the long run, so an idle tab cannot end it.

Part 1 tests and measures flux. Part 2 runs vLLM twice: as released, and with the one-line
change from the unmerged PR #55380 that lets it use FlashInfer on a T4. Results are written
after every step, so a failure in part 2 keeps part 1."""

SETUP = """import base64, io, os, subprocess, sys, zipfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Kaggle gives two T4s; every engine gets one
os.environ["PYTHONPATH"] = "/kaggle/working/flux/src"
ROOT = Path("/kaggle/working/flux")
Path("/kaggle/temp").mkdir(exist_ok=True)  # for what should not be kept
zipfile.ZipFile(io.BytesIO(base64.b64decode(PROJECT))).extractall(ROOT)
os.chdir(ROOT)
Path("results").mkdir(exist_ok=True)

def sh(command, check=True):
    print("$", command, flush=True)
    code = subprocess.run(command, shell=True, executable="/bin/bash").returncode
    if check and code:
        raise RuntimeError(f"exit code {code}")
    return code

sh("nvidia-smi --query-gpu=name,driver_version,memory.total,ecc.mode.current --format=csv")
sh("python -c 'import torch, sys; print(sys.version, torch.__version__, torch.version.cuda)'")
sh("which nvcc && nvcc --version | tail -2", check=False)"""

MODEL = """found = [p.parent for p in Path("/kaggle/input").rglob("config.json")
         if "1.5b-instruct" in str(p).lower() and list(p.parent.glob("*.safetensors"))]
if found:
    MODEL = str(found[0])
else:
    from huggingface_hub import snapshot_download
    MODEL = snapshot_download("Qwen/Qwen2.5-1.5B-Instruct")
print(MODEL)"""

TESTS = """sh("pip install -q pytest transformers==5.20.0")  # the version flux was tested against
sh(f"FLUX_TEST_MODEL={MODEL} python -m pytest -q --ignore tests/test_paged_attention.py "
   "--ignore tests/test_graphs.py")

# The CUDA kernel had never run on a GPU when this was written. If it fails here, the rest of
# the notebook still measures flux with the portable version, which copies blocks first.
sh("python -m pytest -q -rs tests/test_paged_attention.py -k 'emulated or t4'", check=False)
on_gpu = sh("python -m pytest -q -rs tests/test_paged_attention.py -k test_cuda_kernel_matches",
            check=False)
ATTENTION = "auto" if on_gpu == 0 else "gather"
print("DECODE ATTENTION:", ATTENTION)"""

CALIBRATE = """if ATTENTION == "auto":
    sh(f"python bench/attention.py --model {MODEL} --out results/t4_attention.json", check=False)
sh(f"python bench/first_use.py --model {MODEL} --out results/t4_first_use.json", check=False)
sh(f"python bench/step_parts.py --model {MODEL} --out results/t4_step_parts.json", check=False)
sh(f"python bench/calibrate.py --model {MODEL} --attention {ATTENTION} "
   f"--out results/t4_hardware.json")"""

FLUX = """for workload in ["chat-light", "chat-heavy", "chat-shared-prompt", "agents"]:
    sh(f"python bench/serve.py flux --model {MODEL} --workload {workload} "
       f"--attention {ATTENTION} --out results/t4_flux_{workload}.json")
    sh(f"python bench/predict.py --run results/t4_flux_{workload}.json "
       f"--hardware results/t4_hardware.json")"""

ABLATION = """for name, flags in {
    "static": f"--attention {ATTENTION} --policy static",
    "prefill_first": f"--attention {ATTENTION} --policy prefill_first --step-tokens 2048",
    "no_prefix_cache": f"--attention {ATTENTION} --no-prefix-cache",
    "copying_attention": "--attention gather",
}.items():
    sh(f"python bench/serve.py flux --model {MODEL} --workload chat-shared-prompt {flags} "
       f"--out results/t4_flux_ablation_{name}.json")"""

CAPACITY = """RATES = {0: "1 1.5 2 2.5 3 3.5 4", 1: "2 2.5 3 3.5 4 4.5 5"}  # by window of the trace
sh("python bench/capacity.py predict --hardware results/t4_hardware.json "
   "--seeds 0 1 --out results/t4_capacity_prediction.json", check=False)  # before serving
for window, rates in RATES.items():
    sh(f"python bench/serve.py flux --model {MODEL} --workload azure-chat --seed {window} "
       f"--rates {rates} --attention {ATTENTION} "
       f"--out results/t4_flux_azure-chat_{window}.json")
sh("python bench/capacity.py compare --prediction results/t4_capacity_prediction.json "
   "--runs results/t4_flux_azure-chat_*_at_*.json", check=False)"""

# What a higher limit brings, next to the old one on the same machine, and the clock of the GPU.
AT_ONCE = """watch = subprocess.Popen("nvidia-smi -i 0 --query-gpu=timestamp,clocks.sm,power.draw,"
    "temperature.gpu,clocks_throttle_reasons.active --format=csv -l 2 "
    "> results/t4_clocks.csv", shell=True, executable="/bin/bash", start_new_session=True)
# First of all the demo, as it will run in the cloud, with a recording for its page.
sh(f"python bench/record_demo.py --model {MODEL} --name Qwen2.5-1.5B-Instruct "
   "--out results/t4_demo_recording.json", check=False)
sh(f"python bench/prompt_parts.py --model {MODEL} --out results/t4_prompt_parts.json", check=False)
LIMITS = {256: {0: "2 2.5 3 3.5", 1: "2.5 3 3.5 4 4.5"}, 64: {0: "2.5", 1: "3"}}
for limit, windows in LIMITS.items():
    for window, rates in windows.items():
        sh(f"python bench/serve.py flux --model {MODEL} --workload azure-chat --seed {window} "
           f"--rates {rates} --attention {ATTENTION} --max-running {limit} "
           f"--out results/t4_flux_{limit}_azure-chat_{window}.json", check=False)
os.killpg(watch.pid, 15)"""

# Kaggle's T4s differ in speed by 14 to 30%, so both engines have to be measured on the same one.
SAME_MACHINE = """watch = subprocess.Popen("nvidia-smi -i 0 --query-gpu=timestamp,clocks.sm,"
    "power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv -l 2 "
    "> results/t4_clocks.csv", shell=True, executable="/bin/bash", start_new_session=True)
ENGINES = {"flux": f"python bench/serve.py flux --attention {ATTENTION}",
           "vllm": f"{VPY} bench/serve.py vllm --label '{label}' --vllm-step-tokens 512"}
for turn in (1, 2):
    for engine, serve in ENGINES.items():
        for window, rates in {0: "2.5 3 3.5 4", 1: "3.5 4 4.5 5"}.items():
            sh(f"{serve} --model {MODEL} --workload azure-chat --seed {window} --rates {rates} "
               f"--out results/t4_{engine}_turn{turn}_azure-chat_{window}.json 2>&1 | tail -80",
               check=False)
        for workload in ["chat-light", "chat-heavy", "chat-shared-prompt", "agents"]:
            sh(f"{serve} --model {MODEL} --workload {workload} "
               f"--out results/t4_{engine}_turn{turn}_{workload}.json 2>&1 | tail -20", check=False)
os.killpg(watch.pid, 15)"""

# What vLLM does faster: the same steps in both engines, flux also without its fused kernels.
WATCH = """watch = subprocess.Popen("nvidia-smi -i 0 --query-gpu=timestamp,clocks.sm,"
    "power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv -l 2 "
    "> results/t4_clocks.csv", shell=True, executable="/bin/bash", start_new_session=True)"""

FUSED = """sh("python -m pytest -q -rs tests/test_passes.py tests/test_graphs.py", check=False)
sh(f"python bench/passes.py --model {MODEL} --out results/t4_passes.json", check=False)"""

PROMPT_ATTENTION = """sh("pip install -q pytest transformers==5.20.0")
sh("python -m pytest -q -rs tests/test_prompt_attention.py", check=False)
sh(f"python bench/prompt_attention.py --model {MODEL}"
   " --out results/t4_prompt_attention.json")"""

RECORD_DEMO = """sh(f"python bench/record_demo.py --model {MODEL} --name Qwen2.5-1.5B-Instruct "
   "--out results/t4_demo_recording.json")"""

SIDE_BY_SIDE = """sh(f"python bench/side_by_side.py --model {MODEL}"
   " --out results/t4_side_by_side.json")"""

TRACE = """def trace(name, turn, python, engine):
    sh(f"set -o pipefail; {python} bench/trace_steps.py {engine} --model {MODEL} "
       f"--out results/t4_trace_{name}_turn{turn}.json 2>&1 | tail -30", check=False)
for turn in (1, 2):
    trace("flux_separate", turn, "python", "flux --separate")
    trace("vllm", turn, VPY, "vllm")
    trace("flux", turn, "python", "flux")
trace("flux_graphs", 1, "python", "flux --graphs")
trace("vllm_no_graphs", 1, VPY, "vllm --no-graphs")
os.killpg(watch.pid, 15)"""

# Three ways take turns on one T4. The first is the control: what flux was before.
FUSED_SERVING = """ENGINES = {
    "separate": f"python bench/serve.py flux --separate --attention {ATTENTION}",
    "flux": f"python bench/serve.py flux --attention {ATTENTION}",
    "vllm": f"{VPY} bench/serve.py vllm --label '{label}' --vllm-step-tokens 512"}
for turn in (1, 2):
    for engine, serve in ENGINES.items():
        for workload in ["chat-light", "chat-heavy", "chat-shared-prompt", "agents"]:
            sh(f"{serve} --model {MODEL} --workload {workload} "
               f"--out results/t4_{engine}_turn{turn}_{workload}.json 2>&1 | tail -20", check=False)
        if engine == "separate":
            continue
        for window, rates in {0: "2 2.5 3", 1: "3 3.5 4"}.items():
            sh(f"{serve} --model {MODEL} --workload azure-chat --seed {window} --rates {rates} "
               f"--out results/t4_{engine}_turn{turn}_azure-chat_{window}.json 2>&1 | tail -60",
               check=False)
os.killpg(watch.pid, 15)"""

HUGGING_FACE = """sh(f"python bench/compare_hf.py --model {MODEL} --requests 64 --new-tokens 128 "
   f"--kv-tokens 65536 --out results/t4_vs_hf.json", check=False)"""

IN_TIME = """sh("python bench/capacity.py predict --hardware results/t4_hardware.json --seeds 0 1 "
   "--first-token-target 2 --rates 2 2.5 3 3.5 4 4.5 5 5.5 6 "
   "--out results/t4_capacity_prediction_in_time.json")
for window, rates in {0: "2.5 3 3.5 4 4.5", 1: "4 4.5 5 5.5 6"}.items():
    sh(f"python bench/serve.py flux --model {MODEL} --workload azure-chat --seed {window} "
       f"--rates {rates} --attention {ATTENTION} --first-token-target 2 "
       f"--out results/t4_flux_in_time_azure-chat_{window}.json")
sh("python bench/capacity.py compare --prediction results/t4_capacity_prediction_in_time.json "
   "--runs results/t4_flux_in_time_*_at_*.json")"""

SPECULATE = """sh(f"python bench/speculate.py --model {MODEL} --rounds 2 "
   f"--out results/t4_speculation.json")"""

STRUCTURED = """sh("pip install -q 'jsonschema[format]'")
sh("python bench/structured.py coverage --out results/structured_coverage.json")
sh(f"python bench/structured.py generate --model {MODEL} --out results/t4_structured.json")"""

CALLS = """sh("pip install -q jsonschema")
sh(f"python bench/calls.py --model {MODEL} --out results/t4_calls.json")"""

# All that depends on what the model answers, again: until 2026-12-27 the last token of some prompts
# could not see the prompt.
FLAW = """sh("python -m pytest -q -rs tests/test_model.py", check=False)
sh("python bench/mask_flaw.py --out results/t4_mask_flaw.json", check=False)"""

ROUTING = """sh(f"python bench/routing.py serve --model {MODEL} --workers 2 --requests 600 "
   "--rates 2 3 --routings round-robin fewest-requests least-work "
   "--out results/t4_routing.json")"""

LAUNCHING = """sh("python -m pytest -q tests/test_graphs.py", check=False)
sh(f"python bench/launching.py --model {MODEL} --out results/t4_launching.json")
for workload in ["chat-light", "chat-shared-prompt", "chat-heavy"]:
    for name, flags in {"in_turn": "", "recorded": "--graphs",
                        "recorded_overlap": "--graphs --overlap"}.items():
        sh(f"python bench/serve.py flux --model {MODEL} --workload {workload} {flags} "
           f"--attention {ATTENTION} --out results/t4_flux_{name}_{workload}.json")"""

ADAPTERS = """sh("python -m pytest -q -rs tests/test_adapters.py", check=False)
sh(f"python bench/adapters.py --model {MODEL} --out results/t4_adapters.json")"""

INVARIANCE = """sh("python -m pytest -q -rs tests/test_invariant.py", check=False)
sh(f"python bench/invariance.py --model {MODEL} --out results/t4_invariance.json")"""

# Both GPUs, unlike everywhere else. Processes that wait for each other can hang.
PARALLEL = """both = "CUDA_VISIBLE_DEVICES=0,1 timeout 2400 python bench/parallel.py run"
sh("timeout 900 python -m pytest -q -rs tests/test_parallel.py", check=False)
sh(f"{both} --model {MODEL} --out results/t4_parallel.json", check=False)
BIG = next(p.parent for p in Path("/kaggle/input").rglob("config.json")
           if "7b-instruct" in str(p).lower())
sh(f"{both} --model {BIG} --gpus 2 --counts 1 4 16 32 --out results/t4_parallel_7b.json")"""

MAIN_MEMORY = """sh("python -m pytest -q -rs tests/test_main_memory.py", check=False)
for trace, rates in {"toolagent": "1 1.5", "conversation": "1"}.items():
    sh(f"python bench/main_memory.py run --model {MODEL} --requests 1000 --traces {trace} "
       f"--rates {rates} --out results/t4_main_memory_{trace}.json")"""

ROUND = """sh("python -m pytest -q -rs tests/test_quantized.py tests/test_gptq.py", check=False)
sh("python bench/calibration_text.py --out /kaggle/temp/c4.txt")
def rounded(model, name):
    out = f"/kaggle/temp/{name}"
    sh("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "  # a 7B model leaves little to waste
       f"python -m flux.gptq --model {model} --text /kaggle/temp/c4.txt --out {out}")
    return out"""

SMALL = """SMALL4 = rounded(MODEL, "qwen2.5-1.5b-gptq")"""

FOURBIT = """sh(f"python bench/fourbit.py --models {MODEL} {SMALL4} --out results/t4_fourbit.json")
sh(f"python bench/quality.py --model {MODEL} --rounded {SMALL4} --out results/t4_quality.json")"""

FOURBIT_CALLS = """sh("pip install -q jsonschema")
for name, model in {"float16": MODEL, "gptq": SMALL4}.items():
    sh(f"python bench/calls.py --model {model} --modes held --out results/t4_calls_{name}.json")"""

# Is launching the limit once there is less to read? Both models, with and without graphs.
RECORDED = """for name, model in {"float16": MODEL, "gptq": SMALL4}.items():
    sh(f"python bench/launching.py --model {model} --out results/t4_launching_{name}.json")
    sh(f"python bench/step_parts.py --model {model} --out results/t4_step_parts_{name}.json",
       check=False)"""

# In float16 its weights take 15 GB, which leaves no room on a T4 for anything else.
SEVEN = """BIG = next(p.parent for p in Path("/kaggle/input").rglob("config.json")
           if "7b-instruct" in str(p).lower())
BIG4 = rounded(BIG, "qwen2.5-7b-gptq")
sh(f"python bench/fourbit.py --models {BIG4} --counts 1 4 8 16 32 "
   "--out results/t4_fourbit_7b.json")
sh(f"python bench/launching.py --model {BIG4} --out results/t4_launching_7b.json", check=False)
sh(f"python bench/quality.py --model {BIG4} --only-this --out results/t4_quality_7b.json")
sh("pip install -q jsonschema")
sh(f"python bench/calls.py --model {BIG4} --modes held --out results/t4_calls_7b.json")"""

# Learning by trial and error, on both GPUs. First a short try of everything, because the rest takes
# hours. Then the speed, while nothing else runs. Then the learning rate, which is chosen by
# questions that are neither learned from nor tested on.
GSM8K = """import json
sh("pip install -q pytest transformers==5.20.0")
sh("python -m pytest -q -rs tests/test_training.py tests/test_gsm8k.py")
GSM = f"python bench/gsm8k.py train --model {MODEL} --name Qwen/Qwen2.5-0.5B-Instruct"
sh(f"{GSM} --rounds 2 --most-graded 32 --out /kaggle/temp/try.json")
sh(f"python bench/gsm8k.py speed --model {MODEL} --out results/t4_rollouts.json", check=False)

def side_by_side(runs):
    started = []
    for gpu, (name, flags) in enumerate(runs.items()):
        log = open(f"results/t4_gsm8k_{name}.log", "w")
        command = f"{GSM} {flags} --out results/t4_gsm8k_{name}.json"
        print("$", command, flush=True)
        started.append(subprocess.Popen(command.split(), stdout=log, stderr=subprocess.STDOUT,
                                        env=os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu)}))
    codes = [p.wait() for p in started]
    for name in runs:
        sh(f"tail -n 6 results/t4_gsm8k_{name}.log")
    if any(codes):
        raise RuntimeError(f"exit codes {codes}")

RATES = {"slow": 1e-4, "fast": 4e-4}
side_by_side({n: f"--rounds 40 --no-test --rate {r}" for n, r in RATES.items()})
def at_the_end(name):
    return json.loads(Path(f"results/t4_gsm8k_{name}.json").read_text())["aside"]["40"]["accuracy"]
RATE = RATES[max(RATES, key=at_the_end)]
print("CHOSEN RATE", RATE, {n: at_the_end(n) for n in RATES})
side_by_side({f"seed{s}": f"--rounds 200 --rate {RATE} --seed {s}" for s in (1, 2)})"""

SERVER = """import json, time, urllib.request
server = subprocess.Popen([sys.executable, "-m", "flux.server", "--model", MODEL])
def ask(question):
    body = {"messages": [{"role": "user", "content": question}], "max_tokens": 120}
    url = "http://127.0.0.1:8000/v1/chat/completions"
    reply = json.load(urllib.request.urlopen(url, json.dumps(body).encode(), timeout=120))
    return {"question": question, "answer": reply["choices"][0]["message"]["content"]}
try:
    for _ in range(120):
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            break
        except OSError:
            time.sleep(1)
    answers = [ask(q) for q in ("Why is the sky blue?", "Write a haiku about GPUs.",
                                "What is 17 * 23? Think step by step.")]
    print(json.dumps(answers, indent=1, ensure_ascii=False))
    Path("results/t4_server_answers.json").write_text(json.dumps(answers, indent=1))
finally:
    server.terminate()
    server.wait()"""

VLLM = """sh("pip install -q uv && uv venv -q /kaggle/temp/vllm --python 3.12")
sh("uv pip install -q -p /kaggle/temp/vllm vllm==0.36.0 --torch-backend=auto")
VPY = "/kaggle/temp/vllm/bin/python"
sh(f"{VPY} -c 'import torch; assert torch.cuda.is_available(), \\"driver too old?\\"'")

# FlashInfer compiles its kernels on first use and links them against libcuda.so, which this image
# only has under its versioned name.
import ctypes
ctypes.CDLL("libcuda.so.1")
driver = next(line.split()[-1] for line in open("/proc/self/maps") if "libcuda.so" in line)
Path("/kaggle/temp/lib").mkdir(parents=True, exist_ok=True)
link = Path("/kaggle/temp/lib/libcuda.so")
if not link.exists():
    link.symlink_to(driver)
os.environ["LIBRARY_PATH"] = "/kaggle/temp/lib"

def vllm(tag, label, flags=""):
    for workload in ["chat-light", "chat-heavy", "chat-shared-prompt", "agents"]:
        log = f"results/t4_vllm_{tag}_{workload}.log"
        sh(f"set -o pipefail; {VPY} bench/serve.py vllm --model {MODEL} --workload {workload} "
           f"--label '{label}' {flags} --out results/t4_vllm_{tag}_{workload}.json "
           f"2>&1 | tee {log} | tail -20")
        sh(f"grep -iE 'attention backend|_ATTN|FLASHINFER' {log} | head -5", check=False)
"""

STOCK = """vllm("stock", "stock 0.36.0")"""

PATCH = """import re
backend = next(Path("/kaggle/temp/vllm").rglob("vllm/v1/attention/backends/flashinfer.py"))
source = backend.read_text()
old = "return capability >= DeviceCapability(8, 0) and capability <= DeviceCapability("
assert source.count(old) == 1, "vLLM changed; read PR #55380 again before patching"
backend.write_text(source.replace(old, old.replace("(8, 0)", "(7, 5)")))
label = "0.36.0 with the capability floor from PR 55380"  # stored with the results"""

VLLM_WORKLOADS = """vllm("pr55380", label)
vllm("pr55380_512", label, "--vllm-step-tokens 512")  # as many tokens per step as flux"""

VLLM_CAPACITY = """for window, rates in RATES.items():
    sh(f"{VPY} bench/serve.py vllm --model {MODEL} --workload azure-chat --seed {window} "
       f"--rates {rates} --label '{label}' --vllm-step-tokens 512 "
       f"--out results/t4_vllm_pr55380_512_azure-chat_{window}.json 2>&1 | tail -150")
sh("python bench/capacity.py compare --prediction results/t4_capacity_prediction.json "
   "--runs results/t4_*_azure-chat_*_at_*.json")"""

TUNE = """sh("pip install -q pytest")
sh("python -m pytest -q -rs tests/test_paged_attention.py -k test_cuda_kernel_matches")
sh("python bench/tune_cuda.py --out results/t4_tuning.json")
sh(f"python bench/attention.py --model {MODEL} --out results/t4_attention.json")
sh(f"python bench/first_use.py --model {MODEL} --out results/t4_first_use.json")
sh(f"python bench/step_parts.py --model {MODEL} --out results/t4_step_parts.json")"""

COLLECT = """import json, shutil
rows = []
for path in sorted(Path("results").glob("t4_*.json")):
    run = json.loads(path.read_text())
    if "summary" in run:
        rows.append((path.stem, run["summary"]))
keys = ["output_tokens_per_s", "ttft_p50", "ttft_p95", "gap_p50", "gap_p99", "met_target_fraction"]
print(f"{'':40}" + "".join(f"{k[:13]:>15}" for k in keys))
for name, summary in rows:
    print(f"{name:40}" + "".join(f"{summary[k]:15.4g}" for k in keys))
shutil.make_archive("/kaggle/working/flux_results", "zip", "results")"""


PACKED = ("src/flux/*.*", "bench/*.py", "tests/**/*.*", "pyproject.toml")
LEFT_OUT = {"tests/test_charts.py", "tests/test_notebook.py", "tests/test_kubernetes.py"}
"""They check pictures, the notebook and a cluster, of which the GPU machine has none."""


def pack() -> bytes:
    """What the notebook carries of this repository, as a zip file. All of its tests have to pass
    with nothing else, because the notebook ends if they do not."""
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
        for pattern in PACKED:
            for file in sorted(ROOT.glob(pattern)):
                name = file.relative_to(ROOT).as_posix()
                if file.suffix != ".pyc" and name not in LEFT_OUT:
                    archive.write(file, name)
    return packed.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        nargs="+",
        default=[],
        choices=[
            "tune",
            "flux",
            "vllm",
            "capacity",
            "structured",
            "calls",
            "answers",
            "order",
            "launching",
            "routing",
            "fourbit",
            "recorded",
            "seven",
            "memory",
            "parallel",
            "invariance",
            "adapters",
            "at-once",
            "same-machine",
            "fused",
            "fused-serving",
            "prompt-attention",
            "trace",
            "side-by-side",
            "record-demo",
            "gsm8k",
        ],
    )
    parser.add_argument("--out", type=Path, default=ROOT / "kaggle" / "flux_t4.ipynb")
    args = parser.parse_args()
    project = base64.b64encode(pack()).decode()

    def cell(kind: str, source: str) -> dict:
        extra = {"execution_count": None, "outputs": []} if kind == "code" else {}
        return {
            "cell_type": kind,
            "metadata": {},
            "source": source.splitlines(keepends=True),
            **extra,
        }

    def survives(source: str) -> str:
        """The cell, but an error in it is printed and the notebook goes on to the next one."""
        body = textwrap.indent(source, "    ")
        return f"import traceback\ntry:\n{body}\nexcept Exception:\n    traceback.print_exc()"

    flux = [
        CALIBRATE,
        SERVER,
        CAPACITY,
        IN_TIME,
        SPECULATE,
        STRUCTURED,
        FLUX,
        LAUNCHING,
        ABLATION,
        HUGGING_FACE,
    ]
    patched = [VLLM_WORKLOADS, VLLM_CAPACITY]
    vllm = [VLLM, PATCH, VLLM_WORKLOADS]
    parts = {
        "flux": flux,
        "vllm": vllm,
        "capacity": [CALIBRATE, CAPACITY, SPECULATE, VLLM, PATCH, VLLM_CAPACITY],
        "order": [CALIBRATE, CAPACITY, IN_TIME],
        "launching": [LAUNCHING],
        "structured": [STRUCTURED],
        "calls": [CALLS],
        "answers": [FLAW, CALLS, STRUCTURED, HUGGING_FACE, ROUND, SMALL, FOURBIT_CALLS],
        "routing": [ROUTING],
        "fourbit": [ROUND, SMALL, FOURBIT, FOURBIT_CALLS, SEVEN],
        "recorded": [ROUND, SMALL, RECORDED, SEVEN],
        "seven": [ROUND, SEVEN],
        "memory": [MAIN_MEMORY],
        "parallel": [PARALLEL],
        "invariance": [INVARIANCE],
        "adapters": [ADAPTERS],
        "at-once": [AT_ONCE],
        "same-machine": [VLLM, PATCH, SAME_MACHINE],
        "fused": [WATCH, FUSED, VLLM, PATCH, TRACE],
        "fused-serving": [HUGGING_FACE, VLLM, PATCH, WATCH, FUSED_SERVING],
    }
    alone = {  # without all the other tests
        "tune": [TUNE],
        "prompt-attention": [PROMPT_ATTENTION],
        "trace": [WATCH, VLLM, PATCH, TRACE],
        "side-by-side": [SIDE_BY_SIDE],
        "record-demo": [RECORD_DEMO],
        "gsm8k": [GSM8K, COLLECT],
    }
    if len(args.only) == 1 and args.only[0] in alone:
        chosen = alone[args.only[0]]
    else:
        wanted = [cell for name in args.only for cell in parts[name]]
        wanted = wanted or [*flux, VLLM, STOCK, PATCH, *patched]
        tests = [] if args.only == ["vllm"] else [TESTS]
        chosen = [*tests, *map(survives, dict.fromkeys(wanted)), COLLECT]
    # Learning takes many attempts, so it is done with the smaller model.
    small = MODEL.replace("1.5b", "0.5b").replace("1.5B", "0.5B")
    code = [SETUP, small if args.only == ["gsm8k"] else MODEL, *chosen]
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
            "kaggle": {
                "accelerator": "nvidiaTeslaT4",
                "isGpuEnabled": True,
                "isInternetEnabled": True,
            },
        },
        "cells": [
            cell("markdown", INTRO),
            cell("code", f'PROJECT = "{project}"'),
            *(cell("code", source) for source in code),
        ],
    }
    for i, c in enumerate(notebook["cells"]):
        c["id"] = f"cell-{i}"
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(notebook, indent=1))
    print(f"{args.out} ({args.out.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
