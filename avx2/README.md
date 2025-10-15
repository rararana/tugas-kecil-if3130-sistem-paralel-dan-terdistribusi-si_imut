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
Provide a short description of the purpose of this assignment, the Sobel edge detection algorithm in the given code, and the goal of applying OpenMPI parallelization.



## 2. Theory: Parallelizable Operations
Explain which operations or functions in the program can be parallelized and why.  
Examples:
- Pixel-by-pixel convolution in the Sobel operator is independent and can be distributed across processes.  
- Gradient magnitude and thresholding can also be computed in parallel since each pixel is independent.  
- Image I/O is not parallelized as it does not benefit significantly from MPI.  


## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy
Describe how the workload is divided among MPI processes (e.g., row-wise distribution, block distribution). Mention how many processes you tested.

### 3.2 Code Modifications
Document the changes you made to the code. Use **before vs after** snippets and provide explanations.

Example:

```cpp
// Serial version loop
for (int y = 1; y < in.h - 1; y++) {
    for (int x = 1; x < in.w - 1; x++) {
        ...
    }
}
```
With this
``` cpp
// Parallel version with MPI (row distribution example)
int rowsPerProcess = in.h / world_size;
int startRow = rank * rowsPerProcess;
int endRow   = (rank == world_size - 1) ? in.h - 1 : (startRow + rowsPerProcess);

for (int y = startRow; y < endRow; y++) {
    for (int x = 1; x < in.w - 1; x++) {
        ...
    }
}
```
You may also include screenshots of modified sections and highlight the differences.


## 4. Results and Evaluation

### 4.1 Correctness
- Did the parallel version produce the same output image as the serial version?  
- Show example input and output images for both versions.  

Example (replace with actual images):

| Input Image | Serial Output | Parallel Output |
|-------------|---------------|-----------------|
| ![input](path/to/input.jpg) | ![serial](path/to/serial_output.jpg) | ![parallel](path/to/parallel_output.jpg) |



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
