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
- What worked well in your parallelization approach?  
- What challenges did you face (data distribution, communication, synchronization)?  
- Did you notice any overhead, and how did it affect performance?

Pemrosesan pada algoritma sobel bekerja piksel per piksel sehingga independen yang menyebabkan bisa dilakukan paralelisasi. Penggunaan vektorisasi memungkinkan dilakukannya operasi float pada 8 piksel dalam satu intruksi. Hal tersebut mempercepat pemrosesan gambar dibandingkan menggunakan for loop biasa. Tantangan yang dihadapi adalah membagi piksel gambar. Panjang vektor yang digunakan adalah 8, karena AVX2 menggunakan register 256-bit dan pemrosesan menggunakan tipe data float yang berukuran 32-bit sehingga dalam register AVX2 dapat memuat 8 buah nilai float. Masalah muncul pada baris piksel yang berukuran bukan kelipatan 8 sehingga erdapat piksel sisa yang harus ditangani dengan pemrosesan skalar. Terdapat overhead pada pengumpulan 8 piksel gambar dan penyimpanan 8 float hasil perhitungan, tetapi overhead ini cukup kecil sehingga tidak terlalu mengurangi performa.



## 6. Conclusion
Summarize your findings:  
- Was parallelization effective?  
- Did it improve performance significantly?  
- Any tradeoffs between computation speed and communication overhead?
- 
Paralelisasi menggunakan AVX2 memiliki speedup sebesar 1.2 yang menunjukkan bahwa waktu pemrosesan dapat dikurangi sebesar 1.2 kali. Selain itu, paralelisasi dengan AVX2 juga memiliki efisiensi sebesar 12%. Hal ini membuktikan bahwa paralelisasi dengan AVX2 terbukti efektif. Performa dari pemrosesan juga meningkat cukup signifikan walaupun tidak se-signifikan penggunaan Open-MPI maupun Open-MP yang dapat memanfaatkan beberapa core. Tidak ada tradeoff besar antara kecepatan komputasi dengan overhead komunikasi karena overhead yang signifikan bukan berasal dari komunikasi, tetapi berasal dari pengumpulan dan penyimpanan.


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
