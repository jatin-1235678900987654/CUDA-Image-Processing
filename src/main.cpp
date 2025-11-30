\
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <fstream>
#include <string>
#include <cstring>
#include <filesystem>
#include <cuda_runtime.h>

#include "utils.h"

extern "C" void makeGaussianKernel(float *h_kernel, int radius, float sigma);
extern "C" void conv_horizontal(const float* in, float* out, int width, int height, int channels, const float* kernel, int radius);
extern "C" void conv_vertical(const float* in, float* out, int width, int height, int channels, const float* kernel, int radius);
extern "C" void compute_minmax(const float* in, float* min_out, float* max_out, int total_pixels, int channels);
extern "C" void final_reduce_minmax(const float* block_mins, const float* block_maxs, float* out_mins, float* out_maxs, int blocks, int channels);
extern "C" void apply_contrast_stretch(float* img, int total_pixels, int channels, const float* mins, const float* maxs);

#define CUDA_CHECK(err) if(err != cudaSuccess){ std::cerr<<"CUDA Error: "<<cudaGetErrorString(err)<<" at "<<__FILE__<<":"<<__LINE__<<"\n"; exit(1); }

int main(int argc, char** argv){
    CmdOptions opts;
    if(!parse_cmd(argc, argv, opts)){
        std::cout << "Usage: " << argv[0] << " <input_dir> <output_dir> [sigma=1.0] [radius=3]\n";
        return 1;
    }
    std::filesystem::create_directories(opts.output_dir);
    auto files = list_images_in_dir(opts.input_dir);
    if(files.empty()){
        std::cerr << "No images found in " << opts.input_dir << "\n";
        return 1;
    }
    std::cout << "Found " << files.size() << " images.\n";

    int radius = opts.radius;
    int ksize = 2*radius + 1;
    std::vector<float> h_kernel(ksize);
    makeGaussianKernel(h_kernel.data(), radius, opts.sigma);

    float *d_kernel;
    CUDA_CHECK(cudaMalloc(&d_kernel, sizeof(float)*ksize));
    CUDA_CHECK(cudaMemcpy(d_kernel, h_kernel.data(), sizeof(float)*ksize, cudaMemcpyHostToDevice));

    std::string metrics_path = opts.output_dir + "/metrics.csv";
    std::ofstream metrics(metrics_path, std::ios::out);
    metrics << "filename,width,height,kernel_ms,total_ms\n";

    for(const auto &f : files){
        std::cout << "Processing: " << f << std::endl;
        cv::Mat img = cv::imread(f, cv::IMREAD_COLOR);
        if(img.empty()){
            std::cerr << "Failed to read " << f << std::endl;
            continue;
        }
        int width = img.cols;
        int height = img.rows;
        int channels = img.channels();
        int total_pixels = width * height;

        cv::Mat img_f;
        img.convertTo(img_f, CV_32F, 1.0/255.0);

        float *d_in=nullptr, *d_tmp=nullptr, *d_out=nullptr;
        size_t bytes = sizeof(float) * total_pixels * channels;
        CUDA_CHECK(cudaMalloc(&d_in, bytes));
        CUDA_CHECK(cudaMalloc(&d_tmp, bytes));
        CUDA_CHECK(cudaMalloc(&d_out, bytes));
        CUDA_CHECK(cudaMemcpy(d_in, img_f.ptr<float>(), bytes, cudaMemcpyHostToDevice));

        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start));

        int tx = 128;
        int ty = 8;
        dim3 block(tx, ty, 1);
        dim3 grid( (width + tx -1)/tx, (height + ty -1)/ty, 1);
        size_t sharedBytes = (tx + 2*radius) * ty * sizeof(float) * channels;
        conv_horizontal<<<grid, block, sharedBytes>>>(d_in, d_tmp, width, height, channels, d_kernel, radius);
        CUDA_CHECK(cudaPeekAtLastError());

        dim3 b2(16, 16, 1);
        dim3 g2( (width + b2.x -1)/b2.x, (height + b2.y -1)/b2.y, 1);
        conv_vertical<<<g2, b2>>>(d_tmp, d_out, width, height, channels, d_kernel, radius);
        CUDA_CHECK(cudaPeekAtLastError());

        int threads = 256;
        int blocks = std::min(1024, (total_pixels + threads -1)/threads);
        size_t perBlockSize = sizeof(float) * channels * 2;
        float *d_block_mins=nullptr, *d_block_maxs=nullptr;
        CUDA_CHECK(cudaMalloc(&d_block_mins, sizeof(float)*channels*blocks));
        CUDA_CHECK(cudaMalloc(&d_block_maxs, sizeof(float)*channels*blocks));
        compute_minmax<<<blocks, threads, perBlockSize>>>(d_out, d_block_mins, d_block_maxs, total_pixels, channels);
        CUDA_CHECK(cudaPeekAtLastError());

        float *d_mins=nullptr, *d_maxs=nullptr;
        CUDA_CHECK(cudaMalloc(&d_mins, sizeof(float)*channels));
        CUDA_CHECK(cudaMalloc(&d_maxs, sizeof(float)*channels));
        int threads2 = 32;
        int blocks2 = (channels + threads2 -1)/threads2;
        final_reduce_minmax<<<blocks2, threads2>>>(d_block_mins, d_block_maxs, d_mins, d_maxs, blocks, channels);
        CUDA_CHECK(cudaPeekAtLastError());

        int t_apply = 256;
        int b_apply = std::min(1024, (total_pixels + t_apply -1)/t_apply);
        apply_contrast_stretch<<<b_apply, t_apply>>>(d_out, total_pixels, channels, d_mins, d_maxs);
        CUDA_CHECK(cudaPeekAtLastError());

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float kernel_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, start, stop));

        cv::Mat out_f(height, width, CV_32FC3);
        CUDA_CHECK(cudaMemcpy(out_f.ptr<float>(), d_out, bytes, cudaMemcpyDeviceToHost));
        cv::Mat out_uchar;
        out_f.convertTo(out_uchar, CV_8UC3, 255.0);

        std::string name = std::filesystem::path(f).filename().string();
        std::string outpath = std::filesystem::path(opts.output_dir) / name;
        cv::imwrite(outpath, out_uchar);

        std::cout << "Done: " << name << " ("<<width<<"x"<<height<<") kernel_ms="<<kernel_ms<<"\n";
        metrics << name << ","<<width<<","<<height<<","<<kernel_ms<<","<<kernel_ms<<"\n";

        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_tmp));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_block_mins));
        CUDA_CHECK(cudaFree(d_block_maxs));
        CUDA_CHECK(cudaFree(d_mins));
        CUDA_CHECK(cudaFree(d_maxs));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }

    metrics.close();
    cudaFree(d_kernel);
    std::cout << "All done.\n";
    return 0;
}
