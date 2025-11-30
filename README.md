# CUDA Image Enhancer — Course Project (GPU Denoise + Contrast Stretch)

**Short:** GPU-accelerated image denoising (separable Gaussian) + per-image contrast stretch implemented in CUDA C++. Processes a directory of images in batch, prints per-image timing, and outputs a CSV of metrics.

## Features
- CUDA separable Gaussian blur (horizontal + vertical kernels) using shared memory tiles.
- GPU contrast stretch (per-channel min/max scaling) applied after blur.
- Batch processing of all images in an input directory.
- Timings measured with `cudaEvent_t`.
- CPU fallback if CUDA unavailable.
- CLI: choose input dir, output dir, gaussian sigma, kernel radius, and logging.

## Requirements
- Linux or macOS with NVIDIA GPU and CUDA Toolkit (tested with CUDA 11+)
- OpenCV (4.x) development headers and pkg-config
- nvcc (NVIDIA CUDA compiler)
- C++17 capable compiler

## Build
Make sure OpenCV and CUDA are installed. Then from repository root:
```bash
chmod +x build.sh
./build.sh
```
This creates `bin/cuda_image_enhance`.

## Usage
```bash
# Example: process all images under ./data (user-provided) and write results to ./results
./bin/cuda_image_enhance --input ./data --output ./results --sigma 1.2 --radius 3
```

Run the helper:
```bash
chmod +x run.sh
./run.sh ./data ./results 1.2 3
```

## Output
- Processed images are written to the output directory preserving names.
- A `metrics.csv` is appended in the output dir with columns:
  `filename,width,height,kernel_ms,total_ms`
- Per-run log is printed to stdout — consider redirecting to a file.

## How to publish to GitHub
1. `git init`
2. `git add .`
3. `git commit -m "My CUDA image enhancer project"`
4. Create a new repository on GitHub and push.

## Notes for graders
- No sample images included to keep repo small. Put test images under `data/` before running.
- If CUDA is missing, the binary prints a message and attempts a CPU fallback.

## Author
Jatin Sharma — Course Project
