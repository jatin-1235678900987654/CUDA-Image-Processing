#!/usr/bin/env bash
set -e
if [ $# -lt 2 ]; then
  echo "Usage: $0 <input_dir> <output_dir> [sigma=1.0] [radius=3]"
  exit 1
fi
INPUT=$1
OUTPUT=$2
SIGMA=${3:-1.0}
RADIUS=${4:-3}
mkdir -p "$OUTPUT"
./bin/cuda_image_enhance "$INPUT" "$OUTPUT" "$SIGMA" "$RADIUS"
