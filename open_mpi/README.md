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
The purpose of this assignment is to study task partitioning so that tasks can be executed in parallel and distributed across multiple machines, making the workflow more efficient and reducing the time spent waiting for other tasks to complete. In this assignment, parallelization and distribution are applied to the Sobel algorithm, which is used to detect edges in images by utilizing a 3x3 convolution matrix to identify changes in pixel values. The gradient is then calculated to determine its magnitude, which is used to produce the output pixel values according to the selected operation mode (gradient magnitude, binary threshold, or multi-level threshold).



## 2. Theory: Parallelizable Operations
- The multiplication of each pixel with the convolution matrix to produce sx and sy can be parallelized because the computation is performed per pixel. This allows the task to be divided and executed concurrently by multiple processes, as each pixel calculation is independent of the others.
- The calculation of gradient magnitude and thresholding can also be done in parallel since these operations can be computed for each pixel without relying on information from other pixels


## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy
In the serial version, a single process handles all pixels of an image using the Sobel function. However, the Sobel function performs computations on each pixel independently, without requiring information from other pixels. Within the nested loops, pixels are processed according to the width (w) and height (h) of the image. Therefore, image processing can be further divided. In this program, we split the image by rows. The image rows are evenly distributed among the workers (number of processes - 1). Each worker then applies the Sobel algorithm to its assigned rows and sends the results back to the master. This parallelization has been tested with 2 and 4 processes.

### 3.2 Code Modifications
#### First Modification
```cpp
    int mode;
    std::vector<int> thresholds;
    
    if (n == 0) {
        mode = 0; // gradient magnitude
    } else if (n == 1) {
        mode = 1; // Binary threshold
        thresholds.push_back(128);
    } else {
        mode = 2; // Multi-level thresholds
        for (int i = 1; i < n; i++) {
            int threshold = (255 * i) / n;
            thresholds.push_back(threshold);
        }
    }
```
With this
``` cpp
// Parallel version with MPI
    if (my_rank == 0) { // MASTER
        ...
        if (n == 0) {
            mode = 0; // gradient magnitude
        } else if (n == 1) {
            mode = 1; // Binary threshold
            thresholds.push_back(128);
        } else {
            mode = 2; // Multi-level thresholds
            for (int i = 1; i < n; i++) {
                int threshold = (255 * i) / n;
                thresholds.push_back(threshold);
            }
        }
        
        t0 = std::chrono::high_resolution_clock::now();
        img = loadJPG(inputFile);
        t1 = std::chrono::high_resolution_clock::now();
    }
    
    ...
    
    MPI_Bcast(&img_h, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&img_w, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&mode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
    ...
    
    MPI_Bcast(thresholds.data(), thresholds_size, MPI_INT, 0, MPI_COMM_WORLD);
```
In the serial version, the image is loaded and the input mode and thresholds are stored as global variables for direct use. In the parallel version, the thresholds and mode are still stored as global variables but are broadcast to the worker processes, while the image is loaded only by the master process. <br><br><br>

#### Second Modification
```cpp
    int mode;
    std::vector<int> thresholds;
    
    if (n == 0) {
        mode = 0; // gradient magnitude
    } else if (n == 1) {
        mode = 1; // Binary threshold
        thresholds.push_back(128);
    } else {
        mode = 2; // Multi-level thresholds
        for (int i = 1; i < n; i++) {
            int threshold = (255 * i) / n;
            thresholds.push_back(threshold);
        }
    }
```
With this
``` cpp
// Parallel version with MPI
    if (my_rank == 0) { // MASTER
        Image final_img = img;
        auto t2 = std::chrono::high_resolution_clock::now();

        int rows_to_process = img.h > 1 ? img.h - 2 : 0;
        int num_workers = comm_sz > 1 ? comm_sz - 1 : 1;
        int num_of_rows = rows_to_process / num_workers;
        int remainder = rows_to_process % num_workers;
        
        int last = 1;
        for(int i=1; i<comm_sz; i++){
            ...
        }

        std::vector<int> recv_cnt(comm_sz);
        std::vector<int> displs(comm_sz);
        int curr_displs = 0;

        for(int i=0; i<comm_sz; i++){
            ...
        }

        unsigned char* final_recv = &final_img.at(0, 1);
        
        MPI_Gatherv(nullptr, 0, MPI_UNSIGNED_CHAR, final_recv, recv_cnt.data(), displs.data(), MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

        ...
    } else { // WORKER
        ...
        
        int recv_count = (count + 2) * img_w;
        std::vector<unsigned char> recv_buf(recv_count); 

        MPI_Recv(recv_buf.data(), recv_count, MPI_UNSIGNED_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        
        Image img_send {
            img_w,
            count+2,
            recv_buf
        };
        Image res = sobel(img_send, mode, thresholds);
        unsigned char* send_ptr = &res.at(0, 1);
        int send_count = (res.h - 2) * res.w;
        MPI_Gatherv(send_ptr, send_count, MPI_UNSIGNED_CHAR, nullptr, nullptr, nullptr, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
        std::cout << "Rank " << my_rank << " completed." "\n";
    }
```
In the serial version, the Sobel function is called directly in the main function to process the entire image. In the parallel version, the Sobel function is called by the worker processes, each of which receives a portion of the image rows to process and then sends the results back to the master process.


## 4. Results and Evaluation

### 4.1 Correctness

| Input Image | Serial Output | Parallel Output |
|-------------|---------------|-----------------|
| ![input](../test_cases/snake.jpg) | ![serial](https://github.com/user-attachments/assets/adced94e-3627-4b1f-bc69-3dddd3c6e1ab) | ![parallel](https://github.com/user-attachments/assets/5213ab4f-3fbc-4226-b962-5211945151c3) |

As seen above, the parallel version produce the same output image as the serial version. 

### 4.2 Performance Comparison
The comparison here uses n = 4 (3 thresholds).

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
For this calculation we used the parallel version with 8 cores and data from the image snake.jpg
- **Speedup** = 315 / 126 = 2.5
- **Efficiency** = 2.5 / 8 = 0.3125 = 31.25%



## 5. Discussion
The parallelization approach can produce an image identical to the serial version, which is desirable since it achieves the same result in less time. However, implementing parallelization requires careful consideration of how data (in this case, image pixels) is distributed among multiple workers and how the master and workers communicate. Observing the performance of the parallel version, the speedup from 2 cores to 4 cores is significant compared to the speedup from 4 cores to 8 cores. This is likely due to the increasing overhead as the number of cores grows. Such overhead arises from communication and data distribution between the master and workers using MPI_Bcast, MPI_Send, MPI_Recv, and MPI_Gatherv.



## 6. Conclusion
Parallelization can reduce processing time by up to 2.5 times. Based on calculations, the parallel implementation also achieves an efficiency of 31.25%, demonstrating that parallelization is effective. As the number of cores increases, computation speed improves, but communication overhead between processes also grows. This introduces the possibility that communication overhead may outweigh the computational gains, reducing parallel efficiency. However, for large images, most of the time is spent on computation, making the impact of communication overhead relatively smaller, and therefore parallelization becomes more efficient.

## 7. References
IF3230 Slide - Paralel Programming Model: Distributed Memory<br>
HPC Tutorials - Message Passing Interfaces (MPI), https://hpc-tutorials.llnl.gov/mpi/<br>
MPICH - MPI Docs, https://www.mpich.org/static/docs/v3.1/www3/

## 8. How to Run
1. Compile the parallel code (mpi.cpp)
```bash
mpic++ mpi.cpp -o mpi`pkg-config --cflags --libs opencv4`
```
2. Run the executable
```bash
mpirun -n p ./mpi n input.jpg output.jpg  > output.txt
```

If using a hostfile, run the executable as follows:
```bash
mpirun --hostfile hostfile ./mpi n input.jpg output.jpg  > output.txt
````
n = number of thresholds - 1, which determines whether the program runs in mode 0, 1, or 2.<br>
p = number of cores/processes.<br>
For the hostfile, include the IP addresses of all hosts that will participate as processes.
