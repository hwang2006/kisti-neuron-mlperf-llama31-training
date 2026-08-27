# KISTI NEURON MLPerf Training: Llama 3.1 8B on NVIDIA H200

This repository documents a reproducible workflow for running the
MLPerf Training Small LLM workload based on Llama 3.1 8B on the
KISTI NEURON cluster using 2 x NVIDIA H200 GPUs.

The workload itself is based on the official MLCommons Training
reference implementation and uses the C4 dataset with NVIDIA NeMo.

> **Important**
>
> The results documented in this repository are reproducibility and
> performance-engineering experiments.
>
> They are not official MLCommons submitted or published benchmark results.

---

## Validated Results

Two 2-GPU H200 configurations were successfully executed on KISTI NEURON.

Both reached the workload quality target:

    validation log-perplexity <= 3.3

| Configuration | TP | DP | Final validation log-ppl | Samples | Time to target |
| --- | ---: | ---: | ---: | ---: | ---: |
| H200 TP1 / DP2 | 1 | 2 | 3.2801718712 | 208864 | 16:16:54.215 |
| H200 TP2 / DP1 | 2 | 1 | 3.2964823246 | 208864 | 16:13:45.207 |

The TP2 run was 189.008 seconds, or approximately 0.32%, faster in this
single pair of measurements.

Because the two experiments used different random seeds and were executed
separately, this small difference should not be interpreted as evidence
that TP2 is inherently faster.

More detailed results are available in:

    docs/results.md

---

# MLCommons Repository vs. KISTI Repository

Two Git repositories are involved in this workflow, and they serve
different purposes.

## 1. MLCommons Training Repository

Official upstream repository:

    https://github.com/mlcommons/training.git

This is the MLCommons reference repository containing the actual
MLPerf Training workloads.

The Llama 3.1 8B workload used in this project is located under:

    small_llm_pretraining/nemo

The MLCommons repository provides the reference implementation,
including:

- Llama 3.1 8B training code
- NVIDIA NeMo-based workload implementation
- benchmark configuration logic
- MLPerf logging integration
- C4 data preparation utilities
- reference container build inputs

This project pins the MLCommons source to:

    aa344c7fb900e82ed19fb94aebfed50c63ab2204

## 2. KISTI NEURON Reproducibility Repository

This repository:

    https://github.com/hwang2006/kisti-neuron-mlperf-llama31-training.git

does not replace or fork the MLCommons reference implementation.

Instead, it provides a KISTI NEURON-specific reproducibility and
performance-engineering workflow around the upstream MLCommons source.

It provides:

- NEURON environment preparation scripts
- MLCommons source checkout and commit pinning
- KISTI-specific runtime wrappers
- H200 2-GPU TP1 / DP2 configuration
- H200 2-GPU TP2 / DP1 configuration
- Singularity container build workflow
- C4 dataset preparation scripts
- tokenizer preparation scripts
- result documentation
- reference container hashes
- reproducibility notes
- troubleshooting support

In short:

    mlcommons/training
        = official MLPerf Training reference workload

    hwang2006/kisti-neuron-mlperf-llama31-training
        = KISTI NEURON reproducibility and performance-engineering workflow

The KISTI scripts prepare a pinned MLCommons source tree and install
the required KISTI-specific runtime files into the upstream workload
directory.

---

# Scope

This repository focuses on:

- KISTI NEURON environment preparation
- NVIDIA H200 2-GPU execution
- MLCommons Training source checkout and commit pinning
- Singularity container preparation
- C4 dataset preparation
- Llama 3.1 8B tokenizer preparation
- KISTI-specific runtime modifications
- TP1 / DP2 benchmark
- TP2 / DP1 benchmark
- result validation
- reproducibility
- troubleshooting

---

# Prerequisites

This workflow assumes that the user has:

- access to the KISTI NEURON cluster
- access to an NVIDIA H200 GPU partition
- an allocation containing 2 x NVIDIA H200 GPUs
- sufficient CPU and system memory
- sufficient Lustre scratch space
- SingularityCE available
- Git available
- network access for source and dataset downloads when required

The successful reference runs used:

    Partition: amd_h200nv_8
    GPUs:      2 x NVIDIA H200

The actual MLPerf Training workload should be executed on an allocated
GPU compute node, not on a login node.

---

# Quick Start

## 0. Define and Create the MLPerf Working Directory

First, define a dedicated working directory for this project.

For example:

    export MLPERF_ROOT=/scratch/$USER/mlperf-training-llama31

Create it:

    mkdir -p "$MLPERF_ROOT"

This directory will contain:

- the KISTI reproducibility repository
- MLCommons Training source
- Singularity containers
- C4 datasets
- tokenizer/model files
- checkpoints
- logs

The resulting directory structure will look approximately like:

    $MLPERF_ROOT/
    ├── kisti-neuron-mlperf-llama31-training/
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

`MLPERF_ROOT` may be changed to another suitable scratch location.

---

## 1. Clone the KISTI Repository

Clone this repository into the working directory:

    git clone \
        https://github.com/hwang2006/kisti-neuron-mlperf-llama31-training.git \
        "$MLPERF_ROOT/kisti-neuron-mlperf-llama31-training"

Enter the repository:

    cd "$MLPERF_ROOT/kisti-neuron-mlperf-llama31-training"

Verify:

    git status

---

## 2. Obtain an H200 2-GPU Allocation

Before running the benchmark, obtain a NEURON allocation with two
NVIDIA H200 GPUs.

An example interactive allocation may look like:

    salloc \
        -p amd_h200nv_8 \
        --gres=gpu:2 \
        -t 2-00:00:00 \
        --comment="field=nlp;appl=pytorch"

Actual Slurm options may depend on the current NEURON policy and
user allocation.

After the allocation is granted, connect to the assigned GPU compute
node.

For example:

    ssh gpuXX

Verify that two H200 GPUs are visible:

    hostname

    nvidia-smi --query-gpu=index,name,memory.total,driver_version \
        --format=csv,noheader

The benchmark scripts expect two visible NVIDIA H200 GPUs.

---

## 3. Check the System

From the cloned KISTI repository, run:

    ./scripts/00_check_system.sh

This prints information about:

- hostname
- operating system
- CPU
- system memory
- GPU
- GPU topology
- NVIDIA driver
- Singularity
- filesystem

A sanitized description of the reference environment is available in:

    reproducibility/system_reference.txt

---

## 4. Prepare the Working Directory Structure

Run:

    ./scripts/01_prepare_directories.sh

This creates the required directories under:

    $MLPERF_ROOT

Because `MLPERF_ROOT` was set to:

    /scratch/$USER/mlperf-training-llama31

all generated source, container, data, model, checkpoint, and log files
will be placed under this project-specific directory.

---

## 5. Prepare the MLCommons Training Source

Run:

    ./scripts/02_prepare_mlcommons_source.sh

This script clones or reuses the upstream MLCommons Training repository:

    https://github.com/mlcommons/training.git

and checks out the pinned commit:

    aa344c7fb900e82ed19fb94aebfed50c63ab2204

The Llama 3.1 8B workload will be located at:

    $MLPERF_ROOT/training/small_llm_pretraining/nemo

The script then installs the KISTI-specific runtime files:

    pretrain_llama31_kisti.py
    run_llama31_kisti.sh

into the MLCommons workload directory.

This keeps the MLCommons reference implementation and the KISTI
reproducibility layer clearly separated.

---

## 6. Build the Singularity Container

Run:

    ./scripts/06_build_container.sh

The reference container is created at:

    $MLPERF_ROOT/containers/mlperf-llama31-h200.sif

The historical KISTI NEURON image was built using:

    singularity build --fakeroot \
        $MLPERF_ROOT/containers/mlperf-llama31-h200.sif \
        mlperf-h200.def

The Singularity definition bootstraps directly from:

    nvcr.io/nvidia/pytorch:25.01-py3

and installs pinned versions of:

- NVIDIA NeMo
- NeMo-Run
- Megatron-Core

Detailed container information is available in:

    containers/README.md

---

## 7. Prepare the Dataset and Tokenizer

There are two possible workflows.

### Recommended Path: Use MLCommons Preprocessed C4

For the fastest and simplest reproduction path, use the preprocessed
dataset provided through the MLCommons download infrastructure.

Run:

    ./scripts/03_download_preprocessed_data.sh

Expected locations:

    $MLPERF_ROOT/data/C4_processed
    $MLPERF_ROOT/models/Llama-3.1-8B

This is the recommended path when the objective is to reproduce the
training benchmark rather than reproduce the entire C4 preprocessing
pipeline.

---

### Optional Path: Rebuild from Raw C4

For full dataset reconstruction, first run:

    ./scripts/04_prepare_raw_c4.sh

Then preprocess the consolidated C4 data:

    ./scripts/05_preprocess_c4_singularity.sh

The raw-data workflow performs:

1. raw C4 download
2. JSON compression
3. consolidation of the 1024 training shards
4. validation dataset preparation
5. NeMo / Megatron preprocessing
6. creation of `.bin` and `.idx` files

The preprocessing script uses the Singularity container built in the
previous step.

CPU parallelism is configurable.

For example:

    WORKERS=16 MAX_PARALLEL_JOBS=4 \
        ./scripts/05_preprocess_c4_singularity.sh

If `WORKERS` is not explicitly specified, the script derives the worker
count from the detected CPU count and `MAX_PARALLEL_JOBS`.

The raw preprocessing path may require substantial:

- storage capacity
- CPU time
- system memory
- Lustre I/O bandwidth

---

## 8. Verify the Benchmark Inputs

Before launching the benchmark, verify the container:

    ls -lh \
        "$MLPERF_ROOT/containers/mlperf-llama31-h200.sif"

Verify the preprocessed C4 dataset:

    du -sh \
        "$MLPERF_ROOT/data/C4_processed"

Verify the required training shards:

    ls -lh \
        "$MLPERF_ROOT/data/C4_processed/c4-train.en_6_text_document.bin" \
        "$MLPERF_ROOT/data/C4_processed/c4-train.en_6_text_document.idx" \
        "$MLPERF_ROOT/data/C4_processed/c4-train.en_7_text_document.bin" \
        "$MLPERF_ROOT/data/C4_processed/c4-train.en_7_text_document.idx"        

Verify the validation data:

    ls -lh \
        "$MLPERF_ROOT/data/C4_processed/c4-validation-91205-samples.en_text_document.bin" \
        "$MLPERF_ROOT/data/C4_processed/c4-validation-91205-samples.en_text_document.idx"

Verify the tokenizer:

    ls -lh \
        "$MLPERF_ROOT/models/Llama-3.1-8B/tokenizer.json" \
        "$MLPERF_ROOT/models/Llama-3.1-8B/tokenizer_config.json"

Verify the KISTI runtime files:

    ls -lh \
        "$MLPERF_ROOT/training/small_llm_pretraining/nemo/pretrain_llama31_kisti.py" \
        "$MLPERF_ROOT/training/small_llm_pretraining/nemo/run_llama31_kisti.sh"

Verify that two H200 GPUs are visible:

    nvidia-smi

---

## 9. Run the H200 TP1 / DP2 Benchmark

Run:

    ./scripts/run_h200_tp1.sh

The configuration is:

    Tensor Parallelism = 1
    Data Parallelism   = 2
    GPUs               = 2
    Micro Batch Size   = 1
    Global Batch Size  = 32

The launcher runs the workload using `nohup`.

Logs are written under:

    $MLPERF_ROOT/logs/mlperf-h200-tp1

The outer Slurm allocation must remain active for the entire training run.

---

## 10. Run the H200 TP2 / DP1 Benchmark

After completing the TP1 run, execute:

    ./scripts/run_h200_tp2.sh

The configuration is:

    Tensor Parallelism = 2
    Data Parallelism   = 1
    GPUs               = 2
    Micro Batch Size   = 1
    Global Batch Size  = 32

Logs are written under:

    $MLPERF_ROOT/logs/mlperf-h200-tp2

---

# Benchmark Configuration

Common configuration used by both successful experiments:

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

---

# C4 Training Region

The MLPerf workload uses the last 256 shards of the 1024 C4 training
shards.

The consolidation mapping is:

    en_0 = raw shards   0-127
    en_1 = raw shards 128-255
    en_2 = raw shards 256-383
    en_3 = raw shards 384-511
    en_4 = raw shards 512-639
    en_5 = raw shards 640-767
    en_6 = raw shards 768-895
    en_7 = raw shards 896-1023

The successful KISTI runs use:

    en_6
    en_7

which corresponds to raw C4 training shards:

    768-1023

---

# Validation Dataset

The raw C4 validation shards are consolidated and the first:

    91,205 samples

are used to create:

    c4-validation-91205-samples.en.json.gz

The first 1,024 validation sequences are used during benchmark
validation.

---

# KISTI-Specific Runtime Modifications

The KISTI-specific runtime files are preserved under:

    patches/

The main files are:

    patches/pretrain_llama31_kisti.py
    patches/run_llama31_kisti.sh

The KISTI runtime additions include:

- selection of the last 256 C4 training shards
- explicit `MAX_LR` handling
- optional initial checkpoint handling
- KISTI-specific runtime configuration

The successful H200 performance measurements used:

    SAVE_CKPT=0
    USE_CKPT=0

Therefore the experimental checkpoint-related changes did not affect
the measured training runs.

Reference diffs against the pinned MLCommons source are available in:

    reproducibility/pretrain_kisti.diff
    reproducibility/run_kisti.diff

---

# Software Stack

Reference container environment:

- Base image: `nvcr.io/nvidia/pytorch:25.01-py3`
- Python 3.12.3
- PyTorch 2.6.0a0+ecf3bae40a.nv25.01
- CUDA 12.8
- NVIDIA NeMo 2.1.0
- NeMo-Run 0.4.0
- Megatron-Core 0.11.0rc0
- Transformer Engine 1.14.0+87fbe81
- NCCL 2.25.1

---

# Reference System

The successful runs were performed on a KISTI NEURON GPU compute node
with:

- 2 x NVIDIA H200 GPUs allocated
- 143771 MiB GPU memory per GPU
- NVIDIA driver 580.105.08
- AMD EPYC 9355 CPU
- Rocky Linux 9.4
- SingularityCE 4.3.4

A sanitized system description is available in:

    reproducibility/system_reference.txt

---

# Reference Container Hashes

The approximately 14 GB SIF image is intentionally not stored in this
Git repository.

The reference SHA256 values are stored in:

    reproducibility/container_reference_sha256.txt

Reference final image:

    d1989069184e2699b16b96019cc753cee00cba72c23fc973d794521cd4c044c1
    mlperf-llama31-h200.sif

Reference cached PyTorch image:

    aebf9d937a62db1bf9bb04be8a64218bdfc50e5772bd9d679c73895f483db6e2
    pytorch-25.01-py3.sif

The Singularity definition itself bootstraps directly from:

    nvcr.io/nvidia/pytorch:25.01-py3

Therefore the separately cached `pytorch-25.01-py3.sif` is provenance
information and is not required to build the final image.

---

# Detailed Results

## H200 TP1 / DP2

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

---

## H200 TP2 / DP1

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

---

## Comparison

| Run | Final validation log-ppl | Samples to target | Time to target |
| --- | ---: | ---: | ---: |
| TP1 / DP2 | 3.2801718712 | 208864 | 16:16:54.215 |
| TP2 / DP1 | 3.2964823246 | 208864 | 16:13:45.207 |

Observed difference:

    189.008 seconds

or approximately:

    0.32%

in favor of TP2 in this specific pair of measurements.

Because the two runs used different random seeds and were separate
experiments, this result should be treated as a single-run observation
rather than a statistically significant TP1-versus-TP2 performance
conclusion.

More details are available in:

    docs/results.md

---

# Interpretation of `eval_accuracy`

The MLPerf log key is named:

    eval_accuracy

For this workload, the logged quantity represents the validation
log-perplexity/loss quality metric.

Lower values are better.

The quality target is:

    validation log-perplexity <= 3.3

Both H200 runs reached this threshold.

---

# Repository Layout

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

---

# Main Scripts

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

---

# Large Files Intentionally Excluded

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

These artifacts are downloaded or generated by the scripts in this
repository.

---

# Reproducibility Notes

A freshly rebuilt Singularity image is not guaranteed to be byte-for-byte
identical to the historical reference SIF.

Although the main source revisions are pinned, the build process also
installs packages from external repositories and includes container
metadata that may change over time.

For reproducibility, verify:

- MLCommons Training commit
- NeMo revision
- NeMo-Run revision
- Megatron-Core revision
- PyTorch version
- CUDA version
- Transformer Engine version
- NCCL version
- dataset shard selection
- tokenizer files
- runtime configuration
- benchmark convergence behavior

The reference image hash provides provenance for the historical container,
while software-version checks and successful convergence provide practical
validation for newly rebuilt environments.

---

# MLPerf Submission Status

This repository uses:

- the MLCommons Training reference workload
- MLPerf logging infrastructure
- the Llama 3.1 8B Small LLM workload

However, the results in this repository are not presented as official
MLCommons submissions.

A formal MLPerf submission additionally requires:

- submission-compliant system metadata
- official compliance procedures
- required run counts
- official result packaging
- MLCommons submission review
- publication through the MLCommons results process

The purpose of this repository is:

    reproducible MLPerf performance engineering
    on the KISTI NEURON system
