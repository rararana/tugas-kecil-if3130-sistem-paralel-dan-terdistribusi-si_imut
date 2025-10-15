# Parallelization Report — Sobel Edge Detection with CUDA

## Team Information
- **Team ID:** 9 
- **Class:** K-01

### Members
| Name      | Student ID |
|-----------|------------|
| Ranashahira Reztaputri    | 13523007        |
| Adinda Putri    | 13523071        |
| Heleni Gratia M T    | 13523107        |



## List of Contents
1. [Introduction](#1-introduction)  
2. [Theory: Parallelizable Operations](#2-theory-parallelizable-operations)  
3. [Code Changes and Implementation](#3-code-changes-and-implementation)  
4. [Results and Evaluation](#4-results-and-evaluation)  
   - [Correctness](#41-correctness)  
   - [Performance Comparison](#42-performance-comparison)  
   - [Speedup and Efficiency](#43-speedup-and-efficiency)  
5. [Discussion](#5-discussion)  
6. [Conclusion](#6-conclusion)  
7. [Additional Notes (Optional)](#7-additional-notes-optional)  
8. [References](#8-references)  
9. [How to Run](#9-how-to-run)  



## 1. Introduction
The purpose of this assignment is to study task parallelization using GPU computing with CUDA, enabling efficient parallel execution of image processing tasks. This assignment applies GPU parallelization to the Sobel edge detection algorithm, which detects edges in images by applying a 3x3 convolution matrix to identify changes in pixel values. The gradient magnitude is then calculated and processed according to the selected operation mode (gradient magnitude, binary threshold, or multi-level threshold).
CUDA leverages the massive parallelism of GPU architecture, where thousands of threads can process pixels simultaneously. This approach is particularly effective for image processing tasks where each pixel can be computed independently.



## 2. Theory: Parallelizable Operations
The Sobel edge detection algorithm contains several operations that are highly suitable for GPU parallelization:
- Convolution Operation: The computation of Sobel operators (Gx and Gy) for each pixel is completely independent. Each pixel requires only its 3x3 neighborhood, making it ideal for parallel execution across thousands of GPU threads.
- Gradient Magnitude Calculation: The computation of gradient magnitude (√(sx² + sy²)) for each pixel is independent and can be performed simultaneously across all pixels.
- Thresholding Operations: Whether binary or multi-level thresholding, each pixel's threshold comparison is independent and can be parallelized effectively.
- Image I/O Operations: Loading and saving images remain serial operations as they involve file system access and don't benefit from GPU parallelization. These operations are performed on the CPU.

The key advantage of CUDA is the massive thread parallelism. CUDA can launch thousands of threads simultaneously, with each thread processing a single pixel or small group of pixels.


## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy
The CUDA implementation uses a 2D grid of thread blocks where each thread processes one pixel of the image. The parallelization strategy is as follows:
1. Thread Organization: The image is divided into 2D blocks of 16×16 threads. Each thread corresponds to one pixel position (x, y).
2. Kernel Execution: The sobel_kernel is launched with a grid configuration that covers the entire image:
- threadsPerBlock = (16, 16) — 256 threads per block
- numBlocks = ((width + 15) / 16, (height + 15) / 16) 
3. Memory Management:
- Input image data is copied from CPU (host) to GPU (device) memory
- Computation is performed entirely on GPU
- Results are copied back to CPU for saving
4. Boundary Handling: Edge pixels (borders) are skipped in the kernel as they don't have complete 3×3 neighborhoods.
5. Number of Parallel Threads: For an image of size W×H, the total number of threads launched is approximately W×H. These threads do not all execute simultaneously, the GPU hardware schedules and executes them in batches based on available resources.
6. Concurrent Execution: The number of threads that actually run concurrently depends on the GPU architecture. For this case (usinhg google collab)

Note:
- NVIDIA T4 (2,560 CUDA cores, 40 SMs): ~40,960 threads can execute simultaneously

The remaining threads are automatically scheduled by the CUDA runtime and execute in subsequent waves as GPU resources become available. This scheduling is transparent to the programmer. We let the 
GPU hardware manage the parallel execution efficiently.

### 3.2 Code Modifications

**Modification 1: Sobel Function Conversion to CUDA Kernel**
```cpp
Image sobel(const Image &in, int mode, const std::vector<int>& thresholds) {
    int Gx[3][3]={{-1,0,1},{-2,0,2},{-1,0,1}};
    int Gy[3][3]={{1,2,1},{0,0,0},{-1,-2,-1}};
    Image out=in;

    for(int y=1;y<in.h-1;y++){
        for(int x=1;x<in.w-1;x++){
            int sx=0, sy=0;
            for(int ky=-1; ky<=1; ky++)
                for(int kx=-1; kx<=1; kx++){
                    int px=in.at(x+kx,y+ky);
                    sx += px * Gx[ky+1][kx+1];
                    sy += px * Gy[ky+1][kx+1];
                }
            int g = std::sqrt(sx*sx + sy*sy);
            // ... 
        }
    }
    return out;
}
```
With this
``` cpp
__global__ void sobel_kernel(const unsigned char *in, unsigned char *out, 
                             int w, int h, int mode, const int *thresholds, 
                             int sizeThresholds) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    int Gx[3][3]={{-1,0,1},{-2,0,2},{-1,0,1}};
    int Gy[3][3]={{1,2,1},{0,0,0},{-1,-2,-1}};

    if (x < 1 || y < 1 || x >= w-1 || y >= h-1) return;

    int sx=0, sy=0;
    for(int ky=-1; ky<=1; ky++)
        for(int kx=-1; kx<=1; kx++){
            int px=in[(y+ky)*w + (x+kx)];
            sx += px * Gx[ky+1][kx+1];
            sy += px * Gy[ky+1][kx+1];
        }

    int g = sqrtf((float)(sx*sx + sy*sy));
    // ...
}
```
Key Differences:
1. Thread Index Calculation: Instead of nested loops, each thread computes its pixel position using blockIdx, blockDim, and threadIdx.
2. Memory Access: Direct 1D array indexing in[y*w + x] instead of the at() method.
3. Parallel Execution: Thousands of threads execute this code simultaneously, each processing a different pixel.

**Modification 2: Memory Management and Kernel Launch**
CUDA Implementation:
```cpp
std::pair<Image, float> sobel_cuda(const Image &in, int mode, 
                                   const std::vector<int>& thresholds_vec) {
    Image out = {in.w, in.h, std::vector<unsigned char>(in.w * in.h)};

    unsigned char *d_in, *d_out;
    int *d_thresholds = nullptr;
    
    // Allocate GPU memory
    cudaMalloc((void**)&d_in, in.w * in.h * sizeof(unsigned char));
    cudaMalloc((void**)&d_out, in.w * in.h * sizeof(unsigned char));
    if (!thresholds_vec.empty()) 
        cudaMalloc((void**)&d_thresholds, thresholds_vec.size() * sizeof(int));

    // Copy data to GPU --> overhead
    cudaMemcpy(d_in, in.p.data(), in.w * in.h, cudaMemcpyHostToDevice);
    if (!thresholds_vec.empty()) 
        cudaMemcpy(d_thresholds, thresholds_vec.data(), 
                   thresholds_vec.size() * sizeof(int), cudaMemcpyHostToDevice);

    // Configure kernel launch
    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((in.w + 15) / 16, (in.h + 15) / 16);

    // ...

    return {out, kernel_ms};
}
```

Notes:
1. Two Timing Measurements: 
  - Total Processing Time: Includes memory allocation, data transfer (CPU-GPU), kernel execution, and cleanup
  - Kernel Time: Pure computation time on GPU, measured using CUDA events
2. Memory Overhead: `cudaMemcpy` operations are significant overhead, especially for small images
3. Error Checking: Production code includes `CHECK()` macro for error handling


## 4. Results and Evaluation

### 4.1 Correctness
The CUDA implementation produces identical output to the serial version, confirming correctness of the parallel algorithm.

| Input Image | Serial Output | Parallel Output |
|-------------|---------------|-----------------|
| ![input](../test_cases/snake.jpg) | ![serial](../serial/output.jpg) | ![parallel](./output.jpg) |



### 4.2 Performance Comparison

**Testing Configuration:**
- **Mode**: n = 4
- **GPU**: NVIDIA GPU (via Google Colab)
- **Thread Configuration**: 16×16 threads per block

#### Serial Version
| Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg |         6        |          35           |       1        |       42      |
| snake.jpg |       20        |         269          |       12       |       301       |
| view.jpg |        38       |          572          |       24         |       634        |

#### Parallel Version
| Image Name | Input Time (ms) | Processing Time (Total+Overhead)(ms) | Kernel Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-----------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg |       6       |          125         |        0.111584       |        1        |       132.111584       |
| snake.jpg |       20        |         114          |       0.190464        |        12      |        146.190464        |
| view.jpg |       42       |           106          |        0.251904       |        24       |         172.251904       |



### 4.3 Speedup and Efficiency
- **Speedup**
Using **snake.jpg** as example:

**Based on Kernel Time (Pure Computation):**
- Serial Processing Time: 269 ms
- CUDA Kernel Time: 0.190 ms
- **Speedup** = 269 / 0.190 = **1,416×**

**Based on Total Time (Including Overhead):**
- Serial Total Time: 301 ms
- CUDA Total Time: 146.190 ms
- **Speedup** = 301 / 146.190 = **2.05×**

- **Efficiency** = Speedup / Number of Processes  
Using a GPU with 2,560 CUDA cores:
- Efficiency = Speedup / Number of Cores
- Efficiency = 1,416 / 2,560 = **0.553 = 55.3%**

However, this metric is **not standard** for GPU computing because:
1. Thousands of threads execute per core (time-multiplexed)
2. Not all cores may be fully utilized for small images
3. Memory bandwidth and latency affect efficiency


## 5. Discussion
### Worked Well
1. **Massive Parallelism**: The GPU's ability to process thousands of pixels simultaneously resulted in extremely fast kernel execution times.

2. **Correctness**: The CUDA implementation produces identical results to the serial version, confirming the parallel algorithm is correct.

3. **Scalability**: The kernel time remains nearly constant regardless of complexity (mode 0, 1, or 2), showing excellent parallel scaling.

4. **Thread Organization**: The 2D grid structure (16×16 blocks) maps naturally to image processing, simplifying the indexing logic.

### Challenges
1. **Memory Transfer Overhead**:
   - **Problem**: The most significant bottleneck is CPU-GPU data transfer.
   - **Impact**: For small to medium images, this overhead negates the speedup gained from parallel processing.
2. **Hardware Dependency**:
   - **Problem**: Local machine lacks NVIDIA GPU support, requiring Google Colab for testing.
   - **Impact**: Limited control over GPU specifications, variable performance across Colab sessions.
   - **Observation**: Different Colab instances may allocate different GPUs (T4, P100, K80), affecting absolute performance numbers.
3. **Efficiency Metrics**:
   - **Problem**: Traditional CPU efficiency metrics don't directly apply to GPU computing.
   - **Challenge**: GPU efficiency depends on factors beyond core count like memory bandwidth, occupancy, cache utilization.

### Performance Analysis
Total Time Slower for CUDA, it's because

The results show an apparent paradox:
- **Kernel time**: 1,416× faster than serial
- **Total time**: Only 2.05× faster (or even slower for small images)

This is explained by **Amdahl's Law**:
```
Speedup = 1 / ((1 - P) + P/S)
```
Where:
- P = Parallelizable fraction 
- S = Speedup of parallel part
- (1-P) = Serial fraction 

CUDA becomes advantageous when:
1. Large Images: It will make Computation time > Transfer overhead
2. Batch Processing: Process multiple images, amortizing transfer cost
3. GPU Pipeline: Keep data on GPU for multiple operations
4. Real-time Processing: Video streams where frames stay in GPU memory

## 6. Conclusion
1. Parallelization Effectiveness: 
- CUDA parallelization is highly effective for the Sobel algorithm, achieving up to 1,416× speedup in pure computation time compared to the serial version.
2. Performance:
- Kernel Performance: Exceptional speedup for actual computation 
- Total Performance: Limited by memory transfer overhead for small or medium images
- Breakeven Point: CUDA becomes advantageous for images large
3. Efficiency: 
- GPU achieves approximately 55% efficiency relative to theoretical peak
- High thread count effectively utilizes GPU's massive parallelism
- Memory bandwidth, is the limiting factor for this algorithm
4. Tradeoffs:
- Significant memory transfer overhead
- Not beneficial for small images when including transfer time
- Requires NVIDIA GPU hardware
- More complex code compared to serial version

## 7. Additional Notes (Optional)
- Since the development machine lacked NVIDIA GPU support, Google Colab was used for testing. 
- Because of significant time due to transferring, so we make the other timer for count only kernel process (ignore overhead, like transfer, etc)



## 8. References
1. CUDA Programming Guide
NVIDIA Corporation. (2024). CUDA C Programming Guide.
https://docs.nvidia.com/cuda/cuda-c-programming-guide/
2. CUDA Installation (Windows)
NVIDIA Developer. CUDA Installation Guide for Microsoft Windows.
https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/
3. CUDA GPU Specifications
NVIDIA Developer. CUDA GPUs.
https://developer.nvidia.com/cuda-gpus
4. Google Colab CUDA Setup
Zubair. (2023). Running CUDA on Google Colab.
https://medium.com/@zubair09/running-cuda-on-google-colab-d8992b12f767
5. Project Notebook
Google Colab Notebook (Team Implementation).
https://colab.research.google.com/drive/1H3jbxH_Ua3RZNzxSX0w6nEbR_tmJUCjT?usp=sharing 
6. Course Materials
IF3230 Parallel and Distributed Computing Slides
Institut Teknologi Bandung


## 9. How to Run
**Prerequisites**
1. NVIDIA GPU with CUDA support 
2. CUDA Toolkit (version 11.0 or later)
3. OpenCV library with development headers
4. C++ Compiler with C++11 support (g++, nvcc)

**Execution**
```
./sobel_cuda <n> <input.jpg> <output.jpg> > output.txt
```
Parameters:
n: Mode selector
- n = 0: Gradient magnitude mode
- n = 1: Binary threshold mode (threshold = 128)
- n ≥ 2: Multi-level threshold mode (n-1 thresholds)
input.jpg: Path to input image
output.jpg: Path to output image
- output.txt: Redirect timing output to text file

Notes: To keep things simple, just click the “Run All” button in the top corner of Google Colab.