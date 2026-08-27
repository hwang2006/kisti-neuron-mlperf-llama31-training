# KISTI NEURON MLPerf Training: Llama 3.1 8B on NVIDIA H200

This repository documents a reproducible workflow for the MLPerf Training
Small LLM pretraining experiments performed on the KISTI NEURON cluster
using 2 x NVIDIA H200 GPUs.

The workload is based on the MLCommons Training reference implementation
for Llama 3.1 8B using the C4 dataset and NVIDIA NeMo.

> **Note**
> These are MLPerf workload reproducibility and performance experiments.
> They are not official MLCommons submitted or published benchmark results.

## Validated results

Both 2-GPU H200 configurations reached the workload quality target of
validation log-perplexity <= 3.3.

| Configuration | TP | DP | Final validation log-ppl | Samples | Time to target |
| --- | ---: | ---: | ---: | ---: | ---: |
| H200 TP1 / DP2 | 1 | 2 | 3.2801718712 | 208864 | 16:16:54.215 |
| H200 TP2 / DP1 | 2 | 1 | 3.2964823246 | 208864 | 16:13:45.207 |

The TP2 run was 189.008 seconds, or about 0.32%, faster in this single
pair of measurements.

Because the two experiments used different random seeds and were run
separately, this small difference should not be interpreted as evidence
that TP2 is inherently faster.

More details are available in:

    docs/results.md

## Scope

This repository focuses on:

- KISTI NEURON environment preparation
- MLCommons Training source checkout and commit pinning
- Singularity container preparation
- C4 dataset and tokenizer preparation
- KISTI-specific runtime modifications
- 2-GPU H200 TP1 / DP2 benchmark
- 2-GPU H200 TP2 / DP1 benchmark
- benchmark result validation
- reproducibility and troubleshooting

## Reference MLCommons source

Repository:

    https://github.com/mlcommons/training.git

Pinned commit:

    aa344c7fb900e82ed19fb94aebfed50c63ab2204

Workload:

    small_llm_pretraining/nemo

The repository workflow checks out this exact MLCommons commit before
installing the KISTI-specific runtime files.

## Reference system

The successful runs were performed on a KISTI NEURON GPU compute node
with:

- 2 x NVIDIA H200 GPUs allocated
- 143771 MiB memory per GPU
- NVIDIA driver 580.105.08
- AMD EPYC 9355 CPU
- Rocky Linux 9.4
- SingularityCE 4.3.4

A sanitized description of the reference system is available in:

    reproducibility/system_reference.txt

## Software stack

Reference container environment:

- Base image: nvcr.io/nvidia/pytorch:25.01-py3
- Python 3.12.3
- PyTorch 2.6.0a0+ecf3bae40a.nv25.01
- CUDA 12.8
- NVIDIA NeMo 2.1.0
- NeMo-Run 0.4.0
- Megatron-Core 0.11.0rc0
- Transformer Engine 1.14.0+87fbe81
- NCCL 2.25.1

Container build details are documented in:

    containers/README.md

## Directory convention

The scripts assume the following root directory by default:

    export MLPERF_ROOT=/scratch/$USER/mlperf

The resulting layout is approximately:

    $MLPERF_ROOT/
    ├── training/
    ├── containers/
    ├── data/
    │   ├── C4/
    │   ├── C4_merged/
    │   └── C4_processed/
    ├── models/
    │   └── Llama-3.1-8B/
    ├── checkpoints/
    └── logs/

`MLPERF_ROOT` can be set to another location if required by the target
system.

## Quick start

### 1. Check the system

Run:

    ./scripts/00_check_system.sh

This prints basic OS, CPU, GPU, topology, Singularity, and filesystem
information.

### 2. Prepare directories

Set the MLPerf working directory:

    export MLPERF_ROOT=/scratch/$USER/mlperf

Then run:

    ./scripts/01_prepare_directories.sh

### 3. Prepare MLCommons source

Run:

    ./scripts/02_prepare_mlcommons_source.sh

This script:

- clones or reuses the MLCommons Training repository
- checks out the pinned commit
- verifies the checked-out commit
- installs the KISTI-specific runtime files into:

      $MLPERF_ROOT/training/small_llm_pretraining/nemo

### 4. Build the Singularity container

Run:

    ./scripts/06_build_container.sh

The historical KISTI NEURON image was built using:

    singularity build --fakeroot \
        /scratch/$USER/mlperf/containers/mlperf-llama31-h200.sif \
        mlperf-h200.def

The repository build script reproduces this build method.

The definition file bootstraps from:

    nvcr.io/nvidia/pytorch:25.01-py3

and installs pinned NeMo, NeMo-Run, and Megatron-Core revisions.

### 5. Prepare the dataset and tokenizer

#### Recommended path: use MLCommons preprocessed data

For the fastest reproduction path, download the MLCommons preprocessed
C4 dataset and tokenizer:

    ./scripts/03_download_preprocessed_data.sh

The expected locations are:

    $MLPERF_ROOT/data/C4_processed
    $MLPERF_ROOT/models/Llama-3.1-8B

#### Optional path: rebuild from raw C4

Helper scripts are also provided for reconstructing the dataset from
raw C4:

    ./scripts/04_prepare_raw_c4.sh
    ./scripts/05_preprocess_c4_singularity.sh

The raw-data path performs:

1. raw C4 download
2. JSON compression
3. consolidation of 1024 training shards into 8 groups
4. extraction of the validation subset
5. NeMo / Megatron preprocessing into `.bin` and `.idx` files

The preprocessing script uses the Singularity container created in the
previous step.

The worker count and preprocessing concurrency may need to be adjusted
to match the available CPU allocation on systems other than the
reference environment.

### 6. Run the H200 benchmarks

#### TP1 / DP2

Run:

    ./scripts/run_h200_tp1.sh

Configuration:

    tensor parallelism = 1
    data parallelism   = 2
    GPUs               = 2
    micro batch size   = 1
    global batch size  = 32

#### TP2 / DP1

Run:

    ./scripts/run_h200_tp2.sh

Configuration:

    tensor parallelism = 2
    data parallelism   = 1
    GPUs               = 2
    micro batch size   = 1
    global batch size  = 32

The launcher starts the training process with `nohup` and writes logs
under:

    $MLPERF_ROOT/logs/

The outer Slurm allocation should remain active for the duration of the
training run.

## Benchmark configuration

Common configuration used by both successful runs:

- Model: Llama 3.1 8B
- Dataset: C4
- Sequence length: 8192
- GPUs: 2 x NVIDIA H200
- Global batch size: 32
- Micro batch size: 1
- Maximum learning rate: 5e-4
- Warmup steps: 512
- Evaluation interval: 12288
- Maximum steps: 1200000
- Checkpoint saving: disabled
- Checkpoint loading: disabled
- `FROM_HF=0`

Parallelism configurations:

| Run | TP | DP | GPUs | MBS | GBS |
| --- | ---: | ---: | ---: | ---: | ---: |
| H200 TP1 / DP2 | 1 | 2 | 2 | 1 | 32 |
| H200 TP2 / DP1 | 2 | 1 | 2 | 1 | 32 |

## C4 training region

The MLPerf workload uses the last 256 shards of the 1024 C4 training
shards.

During consolidation, the raw training shards are grouped as:

    en_0 = raw shards   0-127
    en_1 = raw shards 128-255
    en_2 = raw shards 256-383
    en_3 = raw shards 384-511
    en_4 = raw shards 512-639
    en_5 = raw shards 640-767
    en_6 = raw shards 768-895
    en_7 = raw shards 896-1023

The KISTI runtime option used for the successful runs selects:

    en_6
    en_7

which corresponds to raw shards 768 through 1023.

## Validation dataset

The raw C4 validation shards are consolidated and the first 91,205
samples are used to create:

    c4-validation-91205-samples.en.json.gz

This provides the validation dataset used by the workload.

The first 1,024 validation sequences are used during benchmark
validation.

## KISTI-specific runtime modifications

The repository preserves the KISTI runtime files under:

    patches/

The main files are:

    patches/pretrain_llama31_kisti.py
    patches/run_llama31_kisti.sh

The KISTI pretraining wrapper adds support for:

- selecting the last 256 C4 training shards
- passing `MAX_LR` explicitly
- optional initial checkpoint handling
- KISTI-specific training configuration

The successful performance runs used:

    SAVE_CKPT=0
    USE_CKPT=0

so experimental checkpoint-related changes did not affect the measured
training runs.

Reference diffs against the pinned MLCommons source are available in:

    reproducibility/pretrain_kisti.diff
    reproducibility/run_kisti.diff

## Container build context

The Singularity build context is preserved under:

    containers/

The definition file copies the following files into `/workspace/code`:

- `requirements.txt`
- `callbacks.py`
- `pretrain_llama31.py`
- `run_llama31.sh`
- `config_H200_1x8x1_8b.sh`
- `config_H200_1x2x1_8b.sh`
- `utils/`
- `patches/`

These files are preserved from the MLCommons Training source tree used
to construct the reference container.

The container build inputs are distinct from the KISTI host-side runtime
wrappers under:

    patches/

See:

    containers/README.md

## Reference container hashes

The approximately 14 GB SIF image is intentionally not stored in this
Git repository.

The reference image SHA256 values are recorded in:

    reproducibility/container_reference_sha256.txt

Reference final image:

    d1989069184e2699b16b96019cc753cee00cba72c23fc973d794521cd4c044c1
    mlperf-llama31-h200.sif

Reference cached PyTorch image:

    aebf9d937a62db1bf9bb04be8a64218bdfc50e5772bd9d679c73895f483db6e2
    pytorch-25.01-py3.sif

The Singularity definition itself bootstraps directly from:

    nvcr.io/nvidia/pytorch:25.01-py3

The separately cached `pytorch-25.01-py3.sif` is therefore preserved as
provenance information and is not required as an input to the final
container build.

## Detailed results

### H200 TP1 / DP2

Final successful evaluation:

    eval_accuracy = 3.2801718711853027
    samples_count = 208864

MLPerf events:

    run_start = 1786896330437
    run_stop  = 1786954944652
    status    = success

Elapsed time:

    58614.215 seconds
    16 h 16 m 54.215 s

### H200 TP2 / DP1

Final successful evaluation:

    eval_accuracy = 3.2964823246002197
    samples_count = 208864

MLPerf events:

    run_start = 1786965611445
    run_stop  = 1787024036652
    status    = success

Elapsed time:

    58425.207 seconds
    16 h 13 m 45.207 s

### Comparison

| Run | Final validation log-ppl | Samples to target | Time to target |
| --- | ---: | ---: | ---: |
| TP1 / DP2 | 3.2801718712 | 208864 | 16:16:54.215 |
| TP2 / DP1 | 3.2964823246 | 208864 | 16:13:45.207 |

Observed difference:

    189.008 seconds

or approximately:

    0.32%

in favor of TP2 in this specific pair of measurements.

Because the runs used different random seeds and were separate
experiments, this difference should be treated as single-run variation
rather than a statistically significant TP1-versus-TP2 performance
conclusion.

See:

    docs/results.md

## Interpretation of `eval_accuracy`

The MLPerf log key is named:

    eval_accuracy

For this workload, the logged quantity is the validation
log-perplexity/loss quality metric.

Lower values are better.

The workload target used for these experiments is:

    validation log-perplexity <= 3.3

Both H200 runs reached this threshold.

## Repository layout

    .
    ├── README.md
    ├── configs/
    │   └── h200/
    ├── containers/
    │   ├── README.md
    │   ├── mlperf-h200.def
    │   ├── patches/
    │   └── utils/
    ├── docs/
    │   └── results.md
    ├── patches/
    │   ├── pretrain_llama31_kisti.py
    │   ├── run_llama31_kisti.sh
    │   └── pythonfix/
    ├── reproducibility/
    │   ├── container_reference_sha256.txt
    │   ├── pretrain_kisti.diff
    │   ├── run_kisti.diff
    │   └── system_reference.txt
    ├── results/
    └── scripts/

## Main scripts

| Script | Purpose |
| --- | --- |
| `00_check_system.sh` | Display system and GPU information |
| `01_prepare_directories.sh` | Create the MLPerf working directory structure |
| `02_prepare_mlcommons_source.sh` | Clone and pin the MLCommons Training source |
| `03_download_preprocessed_data.sh` | Download preprocessed C4 and tokenizer |
| `04_prepare_raw_c4.sh` | Download and consolidate raw C4 |
| `05_preprocess_c4_singularity.sh` | Preprocess C4 into Megatron mmap format |
| `06_build_container.sh` | Build the Singularity container |
| `run_h200_tp1.sh` | Launch the H200 TP1 / DP2 benchmark |
| `run_h200_tp2.sh` | Launch the H200 TP2 / DP1 benchmark |

## Large files intentionally excluded

This repository intentionally does not contain:

- raw C4 dataset
- merged C4 dataset
- preprocessed C4 `.bin` files
- preprocessed C4 `.idx` files
- Llama model weights
- Hugging Face model checkpoint shards
- Singularity `.sif` images
- NeMo checkpoints
- generated NumPy dataset indices
- large training logs
- NeMo experiment directories

These artifacts are either downloaded or generated by the scripts in
this repository.

## Reproducibility notes

A freshly rebuilt Singularity image is not guaranteed to be
byte-for-byte identical to the historical reference SIF.

Although the repository pins the main source revisions, the build
process also installs software from external package repositories and
includes container metadata that may change over time.

For reproducibility, verify:

- MLCommons Training commit
- NeMo revision
- NeMo-Run revision
- Megatron-Core revision
- PyTorch and CUDA versions
- Transformer Engine version
- NCCL version
- dataset paths and shard selection
- tokenizer files
- runtime configuration
- benchmark convergence behavior

The reference image hash provides provenance for the image used in the
successful experiments, while software version checks and convergence
results provide practical validation for newly rebuilt environments.

## MLPerf submission status

This repository uses the MLCommons Training workload implementation and
MLPerf logging infrastructure.

However, the results in this repository are not presented as official
MLCommons submissions.

A formal MLPerf submission would additionally require:

- submission-compliant system metadata
- official compliance procedures
- required result packaging
- required run counts
- MLCommons submission review and publication

The purpose of this repository is reproducible performance engineering
and benchmark preparation on KISTI NEURON.
