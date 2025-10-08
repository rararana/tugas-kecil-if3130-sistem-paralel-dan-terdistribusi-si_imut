# Parallelization Report — Sobel Edge Detection with OpenMP

## Team Information
- **Team ID:**  9
- **Class:**  K-01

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
The purpose of this assignment is to study shared-memory parallelization using OpenMP to improve the performance of computationally intensive tasks. In this task, OpenMP is applied to the Sobel edge detection algorithm, which detects edges in an image by calculating the gradient magnitude using two 3×3 convolution matrices to capture horizontal and vertical intensity changes. By dividing the pixel processing among multiple threads running on a single machine, the program can perform faster while maintaining the same output quality, demonstrating the effectiveness of OpenMP in accelerating image processing tasks through parallel computation.



## 2. Theory: Parallelizable Operations
- The multiplication of each pixel with the convolution matrices in the Sobel operator can be parallelized because each pixel’s computation is independent. Using OpenMP, these pixel-by-pixel convolutions can be distributed among multiple threads to process different regions of the image simultaneously.
- The calculation of the gradient magnitude and thresholding for each pixel can also be parallelized, as they depend only on local pixel values and not on results from other parts of the image.
- Image loading and saving (I/O) are not parallelized because they involve sequential file operations and do not gain significant performance improvement from parallel execution in a shared-memory environment.


## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy
In the serial version, a single thread processes all pixels of an image using the Sobel function. However, since each pixel computation in the Sobel operator is independent, the workload can be divided across multiple threads. Using OpenMP, the nested loops that iterate over the image’s width (w) and height (h) are parallelized with the #pragma omp parallel for collapse(2) directive, allowing multiple threads to process different pixels simultaneously. This shared-memory approach automatically divides the iterations among available threads, reducing computation time without requiring explicit data communication. The parallel implementation has been tested with 4 and 8 threads.

### 3.2 Code Modifications
#### First Modification
```cpp
    // Serial version loop
    for (int y = 1; y < in.h - 1; y++) {
        for (int x = 1; x < in.w - 1; x++) {
            // compute sx, sy, g, and write out(x,y)
        }
    }
```
With this
```cpp
    // OpenMP version (shared-memory)
    #pragma omp parallel for collapse(2) schedule(dynamic)
    for (int y = 1; y < in.h - 1; ++y) {
        for (int x = 1; x < in.w - 1; ++x) {
            // compute sx, sy, g, and write out(x,y)
        }
    }
```
In the serial version, the Sobel computation on each pixel is executed sequentially using a single thread. In the OpenMP version, the nested loops are parallelized using the #pragma omp parallel for collapse(2) schedule(dynamic) directive, allowing multiple threads to process pixels simultaneously. This significantly reduces execution time since each pixel’s computation is independent. The collapse(2) clause combines both loops into a single iteration space, while schedule(dynamic) ensures better load balancing across threads.

## 4. Results and Evaluation

### 4.1 Correctness
| Input Image | Serial Output | Parallel Output |
|-------------|---------------|-----------------|
| ![input](../test_cases/snake.jpg) | ![serial](../serial/output.jpg) | ![parallel](output.jpg) |

As seen above, the parallel version using OpenMP produce the same output image as the serial version.

### 4.2 Performance Comparison

#### Serial Version
| Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg |         3        |          9           |       1        |       13      |
| snake.jpg |       13        |         105          |       10       |       128       |
| view.jpg |        31       |          248          |       22         |       301        |

#### Parallel Version
| Image Name | Core Number | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg | 2           |       2       |          8         |        1       |        11       |
| birds.jpg | 4           |       1        |         4          |       1        |       6        |
| birds.jpg | 8           |       1       |           3          |        1       |         5       |
| snake.jpg | 2           |       14       |          68          |       11        |       93      |
| snake.jpg | 4           |       11        |          35          |       10         |       56       |
| snake.jpg | 8           |        11        |           26         |       10       |       47       |


### 4.3 Speedup and Efficiency
For this calculation we used the parallel version with 8 cores and data from the image snake.jpg
- **Speedup** = 128 / 47 = 2.72
- **Efficiency** = 2.72 / 8 = 0.34 = 34%



## 5. Discussion
The OpenMP-based parallelization approach successfully produced output images identical to the serial version, indicating that the parallel computation maintained correctness while improving performance. Since each pixel in the Sobel operation is independent, OpenMP was able to parallelize the nested loops efficiently using a shared-memory model. The performance improvement from 2 to 4 threads was significant, but the gain from 4 to 8 threads was smaller due to overhead from thread management and memory contention. Unlike MPI, OpenMP does not require explicit data distribution or communication between processes; instead, it incurs synchronization and scheduling overhead when managing threads within a single shared memory space. These results show that OpenMP parallelization is highly effective for computation-heavy tasks but may experience diminishing returns as the number of threads increases.



## 6. Conclusion
The OpenMP implementation successfully reduced processing time by up to 2.72 times compared to the serial version, achieving an efficiency of approximately 34%. This demonstrates that shared-memory parallelization can significantly improve performance for pixel-based image processing tasks like Sobel edge detection. However, as the number of threads increases, performance gains gradually decrease due to thread scheduling overhead and shared-memory bandwidth limitations. Despite these tradeoffs, OpenMP proved to be a simple and effective approach for accelerating computation on a single machine while maintaining accurate and consistent output.



## 7. References
IF3130 Slide – Parallel Programming Model: Shared Memory<br>
OpenMP API Specification – https://www.openmp.org/specifications/<br>
OpenMP Tutorial (Lawrence Livermore National Laboratory) – https://hpc-tutorials.llnl.gov/openmp/<br>
OpenCV Documentation – https://docs.opencv.org/



## 8. How to Run
1. Compile the parallel code (mp.cpp)
```bash
g++ -std=c++17 -fopenmp mp.cpp -o mp `pkg-config --cflags --libs opencv4`
```
(For macOS users with Apple Clang, use LLVM Clang which supports OpenMP:)
```bash
/opt/homebrew/opt/llvm/bin/clang++ -std=c++17 -fopenmp mp.cpp -o mp \
`pkg-config --cflags --libs opencv4` \
-L/opt/homebrew/opt/llvm/lib -Wl,-rpath,/opt/homebrew/opt/llvm/lib -lomp
```
2. Run the executable
```bash
OMP_NUM_THREADS=p ./mp n input.jpg output.jpg > output.txt
```
where:<br>
n = number of thresholds - 1, which determines the program mode (0 = gradient magnitude, 1 = binary threshold, 2 = multi-level threshold).<br>
p = number of threads used by OpenMP.
