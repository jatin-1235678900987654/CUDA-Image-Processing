NVCC = nvcc
PKGFLAGS = $(shell pkg-config --cflags --libs opencv4 2>/dev/null || pkg-config --cflags --libs opencv)
CXXFLAGS = -O3 -std=c++17

all:
	@mkdir -p bin
	$(NVCC) -O3 -std=c++17 src/main.cpp src/kernels.cu src/utils.cpp -o bin/cuda_image_enhance $(PKGFLAGS) -Xcompiler -fopenmp
clean:
	rm -rf bin
