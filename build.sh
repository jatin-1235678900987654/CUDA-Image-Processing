#!/usr/bin/env bash
set -e
mkdir -p bin
PKG=`pkg-config --cflags --libs opencv4 2>/dev/null || pkg-config --cflags --libs opencv`
if [ -z "$PKG" ]; then
  echo "Could not find OpenCV pkg-config. Ensure OpenCV dev is installed and pkg-config is configured."
  exit 1
fi
echo "Using pkg-config flags: $PKG"
nvcc -O3 -std=c++17 src/main.cpp src/kernels.cu src/utils.cpp -o bin/cuda_image_enhance $PKG -Xcompiler -fopenmp
echo "Built bin/cuda_image_enhance"
