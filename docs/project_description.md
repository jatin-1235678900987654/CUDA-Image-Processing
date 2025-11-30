# Project Description — CUDA Image Enhancer

## Goal
Implement a GPU-accelerated pipeline to denoise and enhance images in batch. The pipeline demonstrates GPU-friendly design (separable convolution, shared memory tiles, streaming per-image processing) while producing artifacts required by the course rubric.

## Algorithm / Pipeline
1. Load image (host, OpenCV).
2. Upload image to GPU and convert to float32 in [0,1].
3. Denoising: apply a separable Gaussian blur — first a horizontal 1D convolution, then a vertical 1D convolution. Both kernels are implemented in CUDA and use shared memory tiles to reduce global memory accesses and improve cache locality.
4. Contrast enhancement: compute per-channel min and max on GPU (simple reduction) and apply linear contrast stretch:
   out = (in - min) * (255/(max-min + eps))
5. Download processed image and write to disk. Record kernel and total times.

## Implementation notes
- The blur is separable to reduce complexity from O(k^2) to O(2k).
- Shared memory tile size chosen to accommodate border + radius.
- Timings use CUDA events for accurate kernel timing.
- CLI supports batch processing of any number of images (small or large).
- CPU fallback uses OpenCV GaussianBlur and a CPU contrast stretch.

## Proof-of-execution artifacts
- Processed images (in results/ when you run locally).
- metrics.csv with per-image times.
- run_example.log shows an example run summary.
