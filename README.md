> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

# Hyperflare Recipes

Official model recipes, reusable PyTorch and b12x model components, and
qualification drivers for preparing runtime cores served by
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Flare / Helios).

## Design principles

- **Embrace PyTorch and FlashInfer/b12x at build time; serve from Rust.**
  Recipes load checkpoints, autotune b12x operators, compile complete forwards,
  and capture CUDA graphs into a runtime core exported by `ignition` and
  `flare_heliopause`. Helios in `NVIDIA/hyperflare-inference` serves that core
  without Python.
- **Build on the model ecosystem.** Reuse canonical Transformers forwards where
  their dataflow fits, and replace only the smallest coherent modules needed for
  layout, state, or execution control.
- **Share reusable execution mechanisms without a rigid framework.** Keep
  model-specific composition in `hyperflare_recipes/recipes/` and reusable
  projections, MoE, attention, MLA, GDN, Mamba, head exchange, and speculation
  blocks in `hyperflare_recipes/components/`.
- **Keep core Flare small and recipe-free.** Core `ignition` in
  `NVIDIA/hyperflare-inference` owns preparation orchestration, planning,
  export, and the 12 Helios-ABI component interfaces; Helios owns scheduling,
  cache storage, and request handling.

## Repository layout

- `hyperflare_recipes/recipes/` — official model recipes (`deepseek4`,
  `deepseek41`, `gemma4`, `glm53`, `hy4_flash`, `inkling2` including `inkling2_mini`,
  `kimi3`, `kimi31`, `mimo_v2`, `minimax_m3`, `muse_spark`, `nemotron_h`,
  `qwen38`, `qwen38_dense`, `step5`).
- `hyperflare_recipes/components/` — reusable b12x and Triton model building
  blocks.
- `hyperflare_recipes/fixtures/` — operator-tuning benchmark fixtures.
- `hyperflare_recipes/reference/` — numerical reference implementations.
- `hyperflare_recipes/cli.py` — `ignition` CLI entrypoint wrapping
  `ignition.cli.main(...)` from `NVIDIA/hyperflare-inference`.
- `qualify/`, `tests/`, `scripts/`, `tools/` — model qualification drivers,
  benchmarks, and recipe test suites.
- `docs/` — [model preparation and serving](docs/model-preparation.md),
  [model development](docs/model-development.md),
  [preparation development](docs/preparation-development.md),
  [GPU performance work](docs/performance-work.md),
  [direct execution](docs/direct-execution.md),
  [compressed scale layout](docs/tp-checkpoint-layout.md), and
  [commit design review](docs/design-review.md).

## Hy4-flash EXL3 5.66bpw + Vision (SM120 Wave 10)

This fork adds the `hy4_flash` TP2 + Vision recipe for [`EspenJD/Hy4-flash-EXL3-5.66bpw`](https://huggingface.co/EspenJD/Hy4-flash-EXL3-5.66bpw) (220B MoE + FP8 Engram + BF16 DFly2 5-draft speculation + lossless BF16 Vision + 3D M-RoPE + `1.09M` Q8-H32/INT8 KV cache across 2× 96 GiB Blackwell / SM120 GPUs, 100% in VRAM).

> [!TIP]
> **Pre-exported runtime core (zero Python/CUDA build):** For 2× 96 GiB SM120 GPUs, you can skip steps 1–3 below and download the signed Wave 10 runtime core + bundled `flare-linux-x86_64` binary directly from [`EspenJD/Hy4-flash-EXL3-5.66bpw-FLARE`](https://huggingface.co/EspenJD/Hy4-flash-EXL3-5.66bpw-FLARE) (`--revision gb202-tp2`).

### 1. Install `hyperflare-recipes` and `exllamav3` (SM120 kernels)

Requires Linux, Python 3.12, CUDA 12.8–13.x toolkit (`nvcc`), `uv`, and 2× 96 GiB SM120 GPUs with PCIe P2P (`iommu=off`, Resizable BAR):

```sh
git clone https://github.com/EspenJD/hyperflare-recipes.git
cd hyperflare-recipes
uv sync

# Build and install EspenJD/exllamav3 (SM120 Wave 10 CUDA kernels) into .venv
TORCH_CUDA_ARCH_LIST="12.0" uv pip install --python .venv/bin/python \
  --no-build-isolation --no-deps git+https://github.com/EspenJD/exllamav3.git
```

### 2. Download weights and export the TP2 + Vision runtime core

```sh
# Download the 5.66 bpw EXL3 + Vision checkpoint (~174 GiB)
hf download EspenJD/Hy4-flash-EXL3-5.66bpw --local-dir ./Hy4-flash-EXL3-5.66bpw

# Export the signed TP2 + Vision runtime core (~6 min on 2x RTX PRO 6000)
.venv/bin/ignition export ./Hy4-flash-EXL3-5.66bpw \
  --gpus 0,1 --max-concurrency 8 --prefill-chunk-size 4096 --repo-id models/hy4
```

*(You can also pass the catalog alias `hy4-flash-exl3-q1` directly if the snapshot is cached in `HF_HOME`.)*

### 3. Build and run pure-Rust `flare` (`EspenJD/hyperflare-inference`)

```sh
git clone https://github.com/EspenJD/hyperflare-inference.git
cd hyperflare-inference
docker build -t hyperflare:hy4 .   # or: cargo build --locked --release --manifest-path flare-cli/Cargo.toml --bin flare

# Serve the exported core (zero Python at runtime)
flare run ~/.cache/flare/cores/models/hy4/<version> \
  --offline --gpus 0,1 --host 0.0.0.0 --port 8445 --scheduler-policy srpt
```

## Usage

Install dependencies (including `ignition[prepare]` and `flare-heliopause` from
`NVIDIA/hyperflare-inference`) and export a model core:

```sh
uv sync --extra test
.venv/bin/ignition export MODEL --gpus 0
```

Serve the exported core with the native `flare` executable from
`NVIDIA/hyperflare-inference`:

```sh
flare run CORE
```

All core preparation and publishing subcommands (`export`, `debug-serve`,
`bench`, `join`, `keygen`, `key-password`, `sign`, `edit`, `combine`,
`convert`) are provided by `ignition.cli` and inherited automatically. See
[model preparation and serving](docs/model-preparation.md) for hardware setup
and per-model commands.

## Building an independent recipe repository

External recipe repositories do not need to merge into Flare or
`hyperflare-recipes`. Depend on `ignition` from `NVIDIA/hyperflare-inference`
(and optionally `hyperflare-recipes` to reuse b12x model components) and expose
a CLI entrypoint calling `ignition.cli.main`:

```python
from pathlib import Path
from ignition.cli import main as ignition_main
from .recipes import RECIPES

def main(argv=None) -> int:
    return ignition_main(
        argv,
        recipes=RECIPES,
        prog="my-recipes",
        source_roots=(("my_recipes", Path(__file__).resolve().parent),),
    )
```

## Licensing and contributions

Project code is licensed under [Apache 2.0](LICENSE). Contributions require the
Developer Certificate of Origin sign-off described in
[CONTRIBUTING.md](CONTRIBUTING.md) and commit design review in
[docs/design-review.md](docs/design-review.md). Third-party attributions are
listed in [NOTICE](NOTICE); upstream terms remain applicable to third-party code
and assets.

The DeepSeek recipe assets retain their
[MIT license](hyperflare_recipes/recipes/deepseek41/assets/LICENSE). Upstream
chat templates are fetched with the model checkpoints and annotated locally
using bundled insertion patches. Gemma uses pinned Google sources, and Kimi K3 /
K3.1 segmented renderers are included as project code. See
[sampling and frontend metadata](docs/model-development.md#sampling-and-frontend-metadata).
