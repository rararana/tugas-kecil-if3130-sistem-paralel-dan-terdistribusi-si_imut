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
7. [References](#7-references)  
8. [How to Run](#8-how-to-run)  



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
| ![input](../test_cases/snake.jpg) | ![serial](https://github.com/user-attachments/assets/adced94e-3627-4b1f-bc69-3dddd3c6e1ab) | ![parallel](https://github.com/user-attachments/assets/5213ab4f-3fbc-4226-b962-5211945151c3) |



### 4.2 Performance Comparison
Perbandingan di sini menggunakan n = 4 (3 thresholds).

#### Serial Version
| Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg |         6        |          23           |       2        |       31      |
| snake.jpg |       26        |         257          |       32       |       315       |
| view.jpg |        46       |          577          |       55         |       678        |

#### Parallel Version
| Image Name | Core Number | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg | 2           |       8       |          24         |        4       |        36       |
| birds.jpg | 4           |       8        |         12          |       3        |       23        |
| birds.jpg | 8           |       9       |           5          |        3       |         17       |
| snake.jpg | 2           |       24       |          284          |       29        |       337      |
| snake.jpg | 4           |       28        |          110          |       30         |       168       |
| snake.jpg | 8           |        29        |           61         |       36       |       126       |



### 4.3 Speedup and Efficiency
Untuk perhitungan ini digunakan versi paralel dengan 8 cores dan data dari gambar snake.jpg
- **Speedup** = 315 / 126 = 2.5
- **Efficiency** = 2.5 / 8 = 0.3125 = 31.25%



## 5. Discussion
- What worked well in your parallelization approach?  
- What challenges did you face (data distribution, communication, synchronization)?  
- Did you notice any overhead, and how did it affect performance?

Pendekatan paralelisasi dapat menghasilkan image yang sama dengan versi serial. Tentunya hal ini sesuai dengan keinginan karena mampu menghasilkan sesuatu yang sama dengan waktu lebih sedikiti. Namun, untuk membuat paralelisasi, perlu diketahui bagaimana cara mendistribusikan data (dalam kasus ini data piksel gambar) ke beberapa worker dan bagaimana cara master dan worker-worker tersebut berkomunikasi. Jika diperhatikan pada performansi versi paralel, dari 2 core ke 4 core peningkatan performanya signifikan jika dibandingkan pengingkatan performa dari 4 core ke 8 core. Ini dapat disebabkan oleh overhead yang semakin besar seiring bertambahnya jumlah core. Overhead ini berasal dari komunikasi dan distribusi antara worker dengan master dengan menggunakan MPI_Bcast, MPI_Send, MPI_Recv, serta MPI_Gatherv.



## 6. Conclusion
Summarize your findings:  
- Was parallelization effective?  
- Did it improve performance significantly?  
- Any tradeoffs between computation speed and communication overhead?  

Paralelisasi mampu mengurangi waktu pemrosesan sebesar 2.5 kali lebih cepat. Berdasarkan perhitungan, paralelisasi juga memiliki efisiensi sebesar 31.25%. Ini membuktikan bahwa paralelisasi efektif. Seiring bertambahnya jumlah core, kecepatan komputasi semakin meningkat, tetapi communication overhead juga akan semakin besar yang berasal komunikasi antar proses sehingga terdapat kemungkinan coommunication overhead akan melebihi kecepatan komputasi sehingga paralelisasi tidak menjadi efisien. Namun, untuk kasus gambar berukuran besar, komputasi lebih banyak dilakukan sehingga kemungkinan communication overhead lebih besar daripada komputasi akan semakin kecil sehingga paralelisasi akan lebih efisien.


## 7. References
List any references you used (books, lecture notes, research papers, or online sources).

Slide IF3230 - Paralel Programming Model: Distributed Memory
HPC Tutorials - Message Passing Interfaces (MPI), https://hpc-tutorials.llnl.gov/mpi/
MPICH - MPI Docs, https://www.mpich.org/static/docs/v3.1/www3/

## 8. How to Run
1. Kompilasi kode paralel (mpi.cpp)
```bash
mpic++ mpi.cpp -o mpi`pkg-config --cflags --libs opencv4`
```
2. Jalankan executable file
```bash
mpirun -n p ./mpi n input.jpg output.jpg  > output.txt
```

Jika menggunakan hostfile, maka jalankan executable file dengan cara berikut
```bash
mpirun --hostfile hostfile ./mpi n input.jpg output.jpg  > output.txt
````
n = jumlah threshold-1 untuk menentukan masuk mode 0, 1, atau 2
p = jumlah core/process
Untuk hostfile, masukkan ip address semua host yang menjadi process ke dalam hostfile
