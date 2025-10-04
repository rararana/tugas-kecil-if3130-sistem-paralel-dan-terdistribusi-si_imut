# Parallelization Report — Sobel Edge Detection with OpenMPI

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
Provide a short description of the purpose of this assignment, the Sobel edge detection algorithm in the given code, and the goal of applying OpenMPI parallelization.

Tujuan dari tugas ini adalah mempelajari pembagian task sehingga bisa dikerjakan secara parallel dan bisa didistribusikan antar mesin supaya pengerjaan task menjadi lebih efisien dan tidak harus menghabiskan waktu untuk menunggu task lain. Dalam tugas ini, parallelisasi dan distribusi diterapkan pada algoritma Sobel yang digunakan untuk mendeteksi edge dari gambar dengan memanfaatkan matriks konvolusi 3x3 untuk pendeteksi perubahan nilai pada piksel. Gradien kemudian dihitung untuk mengetahui magnitudo gradien yang kemudian dimanfaatkan untuk menghasilkan nilai piksel output berdasarkan mode operasi (gradient magnitude, binary threshold, multi-level threshold).



## 2. Theory: Parallelizable Operations
Explain which operations or functions in the program can be parallelized and why.  
Examples:
- Pixel-by-pixel convolution in the Sobel operator is independent and can be distributed across processes.  
- Gradient magnitude and thresholding can also be computed in parallel since each pixel is independent.  
- Image I/O is not parallelized as it does not benefit significantly from MPI.  

- Operasi perkalian tiap piksel dengan matriks konvolusi untuk menghasilkan sx dan sy bisa diparalelisasi karena perkalian dilakukan per piksel sehingga bisa dibagi sebagai task dan dikerjakan sekaligus oleh banyak process karena tidak bergantung ke satu sama lain.
- Perhitungan magnitudo gradien dan threshold juga dapat dilakukan secara paralel karena dapat dihitung tiap piksel tanpa harus bergantung pada informasi dari piksel lain.


## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy
Describe how the workload is divided among MPI processes (e.g., row-wise distribution, block distribution). Mention how many processes you tested.

Pada serial, satu process mengolah semua piksel dari satu gambar dengan menggunakan algoritma pada fungsi sobel. Tetapi, fungsi sobel melakukan perhitungan per piksel tanpa memerlukan informasi dari piksel lain. Pada nested loop juga piksel yang diproses sesuai dengan w dan h dari gambar. Maka dari itu, untuk pemrosesan gambar dapat dipecah lagi. Dalam program ini, kami menggunakan pemecahan piksel gambar berdasarkan baris. Baris piksel gambar akan dibagi rata berdasarkan jumlah worker (jumlah process-1). Lalu tiap worker akan menerapkan algoritma sobel pada baris piksel yang didapat dan akan mengirimkannya ke master. Paralelisasi ini sudah dicoba pada 2 dan 4 process.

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

#### Serial Version
| Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg |         87        |          22           |       6        |       115      |
| snake.jpg |       23        |         251          |       24       |       298       |
| view.jpg |        40       |          631          |       44         |       715        |

#### Parallel Version
| Image Name | Core Number | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg | 2           |       24       |          27          |        11       |        62       |
| birds.jpg | 4           |       10        |         12          |       4        |       26        |
| birds.jpg | 8           |                 |                       |                  |                 |
| snake.jpg | 2           |       46       |          304          |       35        |       385       |
| snake.jpg | 4           |       24        |          119          |       31         |       174       |
| snake.jpg | 8           |                 |                       |                  |                 |



### 4.3 Speedup and Efficiency
- **Speedup** = Serial Time / Parallel Time  
- **Efficiency** = Speedup / Number of Processes  



## 5. Discussion
- What worked well in your parallelization approach?  
- What challenges did you face (data distribution, communication, synchronization)?  
- Did you notice any overhead, and how did it affect performance?  



## 6. Conclusion
Summarize your findings:  
- Was parallelization effective?  
- Did it improve performance significantly?  
- Any tradeoffs between computation speed and communication overhead?  



## 7. Additional Notes (Optional)
- Suggestions for further improvement (e.g., using hybrid MPI + OpenMP).  
- Observations for different input sizes (small vs large images).  
- Any optimizations beyond the basic parallelization.  



## 8. References
List any references you used (books, lecture notes, research papers, or online sources).



## 9. How to Run
How to run the programs (compiling and running process must atleast)