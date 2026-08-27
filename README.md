# KISTI NEURON MLPerf Training: Llama 3.1 8B on NVIDIA H200

This repository documents and reproduces the MLPerf Training Small LLM
pretraining experiments performed on the KISTI NEURON cluster using
2 x NVIDIA H200 GPUs.

The workload is based on the MLCommons Training reference implementation
for Llama 3.1 8B with the C4 dataset and NVIDIA NeMo.

## Scope

This repository focuses on:

- KISTI NEURON environment preparation
- MLCommons Training source checkout
- Singularity container preparation
- C4 dataset preparation
- Llama 3.1 8B tokenizer preparation
- KISTI-specific runtime modifications
- 2-GPU H200 TP1/DP2 benchmark
- 2-GPU H200 TP2/DP1 benchmark
- Reproducibility and troubleshooting

The results documented here are reproducibility/performance experiments.
They should not be interpreted as official MLCommons submitted results.

## Reference MLCommons source

Repository:

    https://github.com/mlcommons/training.git

Pinned commit:

    aa344c7fb900e82ed19fb94aebfed50c63ab2204

Workload:

    small_llm_pretraining/nemo

## Reference system

The successful runs were performed on a KISTI NEURON GPU node with:

- 2 x NVIDIA H200 GPUs allocated
- 143771 MiB memory per GPU
- NVIDIA driver 580.105.08
- AMD EPYC 9355 CPU
- Rocky Linux 9.4
- SingularityCE 4.3.4

The complete captured system inventory is available under:

    reproducibility/

## Software stack

Reference container:

- Base image: nvcr.io/nvidia/pytorch:25.01-py3
- Python 3.12.3
- PyTorch 2.6.0a0+ecf3bae40a.nv25.01
- CUDA 12.8
- NVIDIA NeMo 2.1.0
- NeMo-Run 0.4.0
- Megatron-Core 0.11.0rc0
- Transformer Engine 1.14.0+87fbe81
- NCCL 2.25.1

See:

    containers/README.md

## Directory convention

The scripts assume:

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

## Quick start

### 1. Check the system

    ./scripts/00_check_system.sh

### 2. Prepare directories

    export MLPERF_ROOT=/scratch/$USER/mlperf

    ./scripts/01_prepare_directories.sh

### 3. Prepare MLCommons source

    ./scripts/02_prepare_mlcommons_source.sh

This checks out the pinned MLCommons commit and installs the KISTI
runtime files into:

    $MLPERF_ROOT/training/small_llm_pretraining/nemo

### 4. Prepare the dataset and tokenizer

For the fastest reproduction path, download the MLCommons preprocessed
dataset and tokenizer:

    ./scripts/03_download_preprocessed_data.sh

For full reproduction starting from raw C4, use:

    ./scripts/04_prepare_raw_c4.sh
    ./scripts/05_preprocess_c4_singularity.sh

### 5. Build the Singularity container

    ./scripts/06_build_container.sh

The historical image was built with SingularityCE `--fakeroot`.

### 6. Run the H200 benchmark

TP1 / DP2:

    ./scripts/run_h200_tp1.sh

TP2 / DP1:

    ./scripts/run_h200_tp2.sh

The launcher writes a nohup log under the corresponding directory in:

    $MLPERF_ROOT/logs/

## Benchmark configuration

Common configuration:

- Model: Llama 3.1 8B
- Dataset: C4
- Sequence length: 8192
- GPUs: 2 x NVIDIA H200
- Global batch size: 32
- Micro batch size: 1
- Maximum learning rate: 5e-4
- Warmup steps: 512
- Evaluation interval: 12288 samples
- Target validation log perplexity: <= 3.3
- Checkpoint saving disabled for the measured runs

Two parallelism configurations were evaluated:

| Run | TP | DP | MBS | GBS |
| --- | ---: | ---: | ---: | ---: |
| H200 TP1 | 1 | 2 | 1 | 32 |
| H200 TP2 | 2 | 1 | 1 | 32 |

## C4 training region

The benchmark training region uses the last 256 of the 1024 C4 training
shards.

The consolidation mapping is:

    en_6 = raw C4 shards 768-895
    en_7 = raw C4 shards 896-1023

The KISTI runtime uses both `en_6` and `en_7`.

The evaluation dataset is based on the first 91,205 samples from the
unshuffled C4 validation dataset.

## Results

Both H200 runs reached the target validation log perplexity.

| Run | Final validation log-ppl | Samples | Time to success |
| --- | ---: | ---: | ---: |
| H200 TP1 / DP2 | 3.2801718712 | 208864 | 16:16:54.215 |
| H200 TP2 / DP1 | 3.2964823246 | 208864 | 16:13:45.207 |

The TP2 run was approximately 189 seconds, or 0.32%, faster in this
single pair of measurements.

Because the runs used different seeds and were performed as separate
experiments, this small difference should not be interpreted as a
statistically significant TP2 advantage.

See:

    docs/results.md

## Repository layout

    .
    ├── README.md
    ├── configs/
    │   └── h200/
    ├── containers/
    ├── docs/
    ├── patches/
    ├── reproducibility/
    ├── results/
    └── scripts/

## Large files intentionally excluded

This repository does not contain:

- C4 raw dataset
- preprocessed C4 `.bin/.idx` files
- Llama model weights
- Singularity SIF images
- NeMo checkpoints
- large training logs

Scripts and documentation are provided to download or regenerate these
artifacts.

## Reproducibility notes

The reference SIF SHA256 is recorded under:

    reproducibility/container_reference_sha256.txt

A freshly rebuilt container is not guaranteed to be byte-identical
because package repositories and container metadata can change over time.

For reproducibility, verify both:

- pinned source revisions and software versions
- runtime benchmark behavior and convergence

