#!/bin/bash
set -e

REAL_USER="${LOGNAME:-$(id -un)}"
export MLPERF_ROOT="${MLPERF_ROOT:-/scratch/${REAL_USER}/mlperf}"

CONTAINER="$MLPERF_ROOT/containers/mlperf-llama31-h200.sif"

MERGED_C4_PATH="$MLPERF_ROOT/data/C4_merged"
PREPROCESSED_PATH="$MLPERF_ROOT/data/C4_processed"
TOKENIZER_PATH="$MLPERF_ROOT/models/Llama-3.1-8B"

mkdir -p "$PREPROCESSED_PATH"

test -f "$CONTAINER" || {
    echo "ERROR: container not found: $CONTAINER"
    exit 1
}

test -d "$MERGED_C4_PATH" || {
    echo "ERROR: merged C4 not found: $MERGED_C4_PATH"
    exit 1
}

test -d "$TOKENIZER_PATH" || {
    echo "ERROR: tokenizer not found: $TOKENIZER_PATH"
    exit 1
}

echo "===== PREPROCESS C4 TRAIN SHARDS ====="

for index in {0..7}; do

    echo "Starting en_${index}"

    singularity exec \
      -B "$MERGED_C4_PATH:/dataset" \
      -B "$PREPROCESSED_PATH:/outputs" \
      -B "$TOKENIZER_PATH:/tokenizer" \
      "$CONTAINER" \
      /bin/bash -lc "
        python3 /workspace/NeMo/scripts/nlp_language_modeling/preprocess_data_for_megatron.py \
          --input /dataset/c4-train.en_${index}.json.gz \
          --output-prefix /outputs/c4-train.en_${index} \
          --tokenizer-library huggingface \
          --tokenizer-type /tokenizer \
          --dataset-impl mmap \
          --workers 128
      " \
      > "$PREPROCESSED_PATH/preprocess_en_${index}.log" 2>&1 &

done

echo
echo "===== PREPROCESS VALIDATION ====="

singularity exec \
  -B "$MERGED_C4_PATH:/dataset" \
  -B "$PREPROCESSED_PATH:/outputs" \
  -B "$TOKENIZER_PATH:/tokenizer" \
  "$CONTAINER" \
  /bin/bash -lc "
    python3 /workspace/NeMo/scripts/nlp_language_modeling/preprocess_data_for_megatron.py \
      --input /dataset/c4-validation-91205-samples.en.json.gz \
      --output-prefix /outputs/c4-validation-91205-samples.en \
      --tokenizer-library huggingface \
      --tokenizer-type /tokenizer \
      --dataset-impl mmap \
      --workers 128
  " \
  > "$PREPROCESSED_PATH/preprocess_validation.log" 2>&1 &

wait

echo
echo "===== VERIFY PREPROCESSED DATA ====="

find "$PREPROCESSED_PATH" \
  -maxdepth 1 \
  \( -name '*.bin' -o -name '*.idx' \) \
  -printf '%f %s bytes\n' \
  | sort

echo
echo "===== SIZE ====="
du -sh "$PREPROCESSED_PATH"

echo
echo "===== SUCCESS ====="
