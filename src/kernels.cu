\
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdio.h>
#include <math.h>

#define CUDA_CHECK(err) if(err != cudaSuccess){ fprintf(stderr, "CUDA Error %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); exit(1); }

extern "C" void makeGaussianKernel(float *h_kernel, int radius, float sigma){
    int size = 2*radius+1;
    float sum = 0.0f;
    for(int i=0;i<size;i++){
        int x = i - radius;
        float v = expf(-(x*x)/(2.0f*sigma*sigma));
        h_kernel[i] = v; sum += v;
    }
    for(int i=0;i<size;i++) h_kernel[i] /= sum;
}

extern "C" __global__ void conv_horizontal(const float* __restrict__ in, float* __restrict__ out, int width, int height, int channels, const float* __restrict__ kernel, int radius){
    extern __shared__ float sdata[];
    int chan = blockDim.z ? threadIdx.z : 0;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if(y >= height) return;

    int tx = threadIdx.x;
    int bx = blockIdx.x * blockDim.x + tx;
    int sharedWidth = blockDim.x + 2*radius;
    int cstride = blockDim.z;

    // cooperative load of shared row
    for(int i = tx; i < blockDim.x + 2*radius; i += blockDim.x){
        int gx = blockIdx.x * blockDim.x + i - radius;
        for(int c=0;c<channels;c++){
            float val = 0.0f;
            if(gx >=0 && gx < width) {
                int idx = (y * width + gx) * channels + c;
                val = in[idx];
            }
            int sidx = (i * channels) + c;
            sdata[sidx] = val;
        }
    }
    __syncthreads();

    if(bx >= width) return;
    for(int c=0;c<channels;c++){
        float sum = 0.0f;
        for(int k=-radius;k<=radius;k++){
            int sidx = (tx + k + radius) * channels + c;
            float kval = kernel[k+radius];
            sum += kval * sdata[sidx];
        }
        int outIdx = (y * width + bx) * channels + c;
        out[outIdx] = sum;
    }
}

extern "C" __global__ void conv_vertical(const float* __restrict__ in, float* __restrict__ out, int width, int height, int channels, const float* __restrict__ kernel, int radius){
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if(x >= width) return;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if(y >= height) return;

    for(int c=0;c<channels;c++){
        float sum = 0.0f;
        for(int k=-radius;k<=radius;k++){
            int gy = y + k;
            float val = 0.0f;
            if(gy >=0 && gy < height){
                int idx = (gy * width + x) * channels + c;
                val = in[idx];
            }
            sum += kernel[k+radius] * val;
        }
        int outIdx = (y * width + x) * channels + c;
        out[outIdx] = sum;
    }
}

extern "C" __global__ void compute_minmax(const float* __restrict__ in, float* __restrict__ min_out, float* __restrict__ max_out, int total_pixels, int channels){
    extern __shared__ float sdata[];
    float* smin = sdata;
    float* smax = sdata + channels;
    int tid = threadIdx.x;
    for(int c=tid; c<channels; c+=blockDim.x){
        smin[c] = 1e30f;
        smax[c] = -1e30f;
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for(int i = idx; i < total_pixels; i += stride){
        for(int c=0;c<channels;c++){
            float v = in[i*channels + c];
            if(v < smin[c]) smin[c] = v;
            if(v > smax[c]) smax[c] = v;
        }
    }
    __syncthreads();

    if(tid == 0){
        int base = blockIdx.x * channels;
        for(int c=0;c<channels;c++){
            min_out[base + c] = smin[c];
            max_out[base + c] = smax[c];
        }
    }
}

extern "C" __global__ void final_reduce_minmax(const float* __restrict__ block_mins, const float* __restrict__ block_maxs, float* __restrict__ out_mins, float* __restrict__ out_maxs, int blocks, int channels){
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if(c >= channels) return;
    float mn = 1e30f;
    float mx = -1e30f;
    for(int b=0;b<blocks;b++){
        float vmin = block_mins[b*channels + c];
        float vmax = block_maxs[b*channels + c];
        if(vmin < mn) mn = vmin;
        if(vmax > mx) mx = vmax;
    }
    out_mins[c] = mn;
    out_maxs[c] = mx;
}

extern "C" __global__ void apply_contrast_stretch(float* __restrict__ img, int total_pixels, int channels, const float* __restrict__ mins, const float* __restrict__ maxs){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for(int i=idx;i<total_pixels;i+=stride){
        for(int c=0;c<channels;c++){
            float v = img[i*channels + c];
            float mn = mins[c];
            float mx = maxs[c];
            float denom = mx - mn;
            if(denom < 1e-6f) denom = 1e-6f;
            float v2 = (v - mn) / denom;
            if(v2 < 0.0f) v2 = 0.0f;
            if(v2 > 1.0f) v2 = 1.0f;
            img[i*channels + c] = v2;
        }
    }
}
