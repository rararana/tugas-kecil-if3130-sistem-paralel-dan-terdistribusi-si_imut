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
| birds.jpg | 1           |      7      |          24          |       37       |      68        |
| snake.jpg | 1           |       33       |         300          |       38        |      371       |



### 4.3 Speedup and Efficiency
For this calculation we used the parallel version with 1 core and data from the image snake.jpg
- **Speedup** = 374 / 371 = 1.008  
- **Efficiency** = 1.008 / 1 = 10.08% 



## 5. Discussion
- What worked well in your parallelization approach?  
- What challenges did you face (data distribution, communication, synchronization)?  
- Did you notice any overhead, and how did it affect performance?  



## 6. Conclusion
Summarize your findings:  
- Was parallelization effective?  
- Did it improve performance significantly?  
- Any tradeoffs between computation speed and communication overhead?  



## 7. References
List any references you used (books, lecture notes, research papers, or online sources).



## 9. How to Run
How to run the programs (compiling and running process must atleast)
