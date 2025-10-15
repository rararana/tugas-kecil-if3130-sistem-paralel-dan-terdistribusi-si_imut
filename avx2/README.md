# Parallelization Report — Sobel Edge Detection with AVX2

## Team Information
- **Team ID:**  9
- **Class:**  K-01

### Members
| Name      | Student ID |
|-----------|------------|
| Ranashahira Reztaputri   |  13523007      |
| Adinda Putri    | 13523071    |
| Heleni Gratia M T    | 13523107    |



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
7. [References](#7-references)  
8. [How to Run](#8-how-to-run)  



## 1. Introduction
The purpose of this assignment is to study program optimization using SIMD (Single Instruction Multiple Data) instructions with AVX2 to improve the performance of computationally intensive tasks. In this task, AVX2 is applied to the Sobel Edge Detection Algorithm, which detects edges in an image by calculating the gradient magnitude using two 3×3 convolution matrices to capture horizontal and vertical intensity changes. By processing 8 pixels simultaneously in a single instruction using 256-bit AVX2 registers, the program can run faster while maintaining the same output quality. This demonstrates the effectiveness of SIMD in accelerating image processing tasks through instruction level parallelism.



## 2. Theory: Parallelizable Operations
- Pixel-by-pixel convolution with Sobel matrices can be parallelized because each pixel's computation is independent. With AVX2, 8 pixels can be processed simultaneously in a single SIMD instruction, where each pixel is multiplied by the Gx and Gy kernels in parallel.
- Gradient magnitude calculation (√(sx² + sy²)) for each pixel can also be parallelized using AVX2 instructions such as _mm256_mul_ps(), _mm256_add_ps(), and _mm256_sqrt_ps(), which operate on 8 float values simultaneously.
- Thresholding can be performed in parallel since each pixel is processed independently based on its gradient value.
- Image loading and saving (I/O) are not parallelized because they involve sequential file operations and do not gain significant performance improvement from parallel execution with SIMD.


## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy
In the serial version, each pixel is processed sequentially using nested loops. But, in the AVX2 implementation, a vectorization strategy is applied by processing 8 pixels at once using 256-bit SIMD registers (__m256).
Each loop iteration:
- Loads 8 adjacent pixels from the image
- Performs Sobel convolution operations for all 8 pixels in parallel
- Computes gradient magnitude for 8 pixels simultaneously
- Stores results to the output image

Note:
For remaining pixels (if image width is not a multiple of 8), they are processed serially with conventional loops.

### 3.2 Code Modifications
```cpp
// Serial version loop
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
        ...
    }
}
```
With this
``` cpp
// Parallel version with AVX2
for (int y = 1; y < in.h - 1; ++y) {
        int x = 1;
        for (; x <= in.w - 9; x += 8) {  // 8 pixels at once
            __m256 sx = _mm256_setzero_ps();
            __m256 sy = _mm256_setzero_ps();

            for (int ky = -1; ky <= 1; ++ky) {
                for (int kx = -1; kx <= 1; ++kx) {
                    // Load 8 pixel values
                    float px_vals[8];
                    for (int i = 0; i < 8; ++i)
                        px_vals[i] = static_cast<float>(in.at(x + kx + i, y + ky));

                    __m256 px = _mm256_loadu_ps(px_vals);
                    __m256 gx = _mm256_set1_ps((float)Gx[ky + 1][kx + 1]);
                    __m256 gy = _mm256_set1_ps((float)Gy[ky + 1][kx + 1]);

                    sx = _mm256_add_ps(_mm256_mul_ps(px, gx), sx); // sx += px * gx
                    sy = _mm256_add_ps(_mm256_mul_ps(px, gy), sy); // sy += px * gy
                }
            }
        ...
        }
}
```
In the serial version, the Sobel calculation for each pixel is performed sequentially one by one. In the AVX2 version, the loop is modified to process 8 pixels simultaneously using SIMD instructions:
1. SIMD register initialization: _mm256_setzero_ps() initializes 256-bit registers to store 8 float values for sx and sy.
2. Parallel data loading: _mm256_loadu_ps() loads 8 pixels at once into a SIMD register.
3. Parallel arithmetic operations:
- _mm256_mul_ps() multiplies 8 pairs of values simultaneously
- _mm256_add_ps() adds 8 pairs of values simultaneously
- _mm256_sqrt_ps() computes the square root of 8 values at once
4. Vectorized gradient calculation: The calculation of √(sx² + sy²) for 8 pixels is performed in several parallel instructions, rather than 8 separate iterations.
5. Handling: A separate loop handles remaining pixels that are insufficient to form a group of 8 pixels.

This approach significantly reduces execution time because 8 operations are performed in approximately the same time as 1 operation in the serial version, leveraging instruction level parallelism provided by modern processors with AVX2 support.

## 4. Results and Evaluation

### 4.1 Correctness
| Input Image | Serial Output | Parallel Output |
|-------------|---------------|-----------------|
| ![input](../test_cases/snake.jpg) | ![serial](../serial/output.jpg) | ![parallel](/avx2/output.jpg) |

As seen above, the parallel version using AVX2 produce the same output image as the serial version.

### 4.2 Performance Comparison
The comparison here uses n = 4 (3 thresholds).

#### Serial Version
| Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg |       12      |          29         |       5         |      46       |
| snake.jpg |      31        |       314         |       29       |      374       |
| view.jpg |       50        |        673        |       46       |       769       |

#### Parallel Version
| Image Name | Core Number | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg | 1           |      7      |          24          |       1       |      31        |
| snake.jpg | 1           |       23       |         262          |       25        |      310       |



### 4.3 Speedup and Efficiency
For this calculation we used the parallel version with 1 core and data from the image snake.jpg
- **Speedup** = 374 / 310 = 1.2 
- **Efficiency** = 1.2 / 1 = 1.2 = 12% 



## 5. Discussion
The Sobel algorithm processes images pixel by pixel, making the operations independent and therefore suitable for parallelization. Vectorization allows performing floating-point operations on 8 pixels in a single instruction, which accelerates image processing compared to using a conventional for-loop. A challenge in this approach is dividing the image pixels correctly. The vector length is 8 because AVX2 uses 256-bit registers, and processing is done using 32-bit floating-point data, so a single AVX2 register can hold 8 float values. A problem arises with image rows whose lengths are not multiples of 8, leaving remaining pixels that must be handled using scalar processing. There is some overhead in loading 8 image pixels and storing 8 float results, but this overhead is small and does not significantly reduce performance.



## 6. Conclusion
Parallelization using AVX2 achieves a speedup of 1.2, indicating that the processing time can be reduced by a factor of 1.2. In addition, AVX2 parallelization has an efficiency of 12%, demonstrating that it is indeed effective. The performance improvement is noticeable, although not as significant as when using Open-MPI or OpenMP, which can leverage multiple cores. There is no major trade-off between computation speed and communication overhead, as the primary overhead does not come from communication but from loading and storing data.


## 7. References
IF3130 Slide - Shared Address Space Model – Vectorization<br>
const.me - SIMD for C++ Developers © 2019-2021 Konstantin


## 8. How to Run
1. Compile the parallel code (avx2.cpp)
```bash
g++ -mavx2 avx2.cpp -o avx2 `pkg-config --cflags --libs opencv4`
```
2. Run the executable
```bash
./avx2 n input.jpg output.jpg > output.txt
```
n = number of thresholds - 1, which determines whether the program runs in mode 0, 1, or 2.
