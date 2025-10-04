#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>
#include <string>
#include <opencv2/opencv.hpp>
#include <stdio.h>
#include <string.h>
#include <mpi.h>

// image struct
struct Image {
    int w, h;
    std::vector<unsigned char> p;
    unsigned char& at(int x, int y) { return p[y * w + x]; }
    const unsigned char& at(int x, int y) const { return p[y * w + x]; }
};

// ini buat iamge load dan save (yang diproses jpg), ini mau di serial atau paralel gaadabedanya
Image loadJPG(const std::string &f) {
    cv::Mat mat = cv::imread(f, cv::IMREAD_GRAYSCALE);
    if(mat.empty()) throw std::runtime_error("Failed to load image");
    Image img{mat.cols, mat.rows, std::vector<unsigned char>(mat.cols * mat.rows)};
    for(int y=0; y<mat.rows; y++)
        for(int x=0; x<mat.cols; x++)
            img.at(x,y) = mat.at<uchar>(y,x);
    return img;
}

void saveJPG(const Image &img, const std::string &f) {
    cv::Mat mat(img.h, img.w, CV_8UC1);
    for(int y=0; y<img.h; y++)
        for(int x=0; x<img.w; x++)
            mat.at<uchar>(y,x) = img.at(x,y);
    cv::imwrite(f, mat);
}

// implementasi algorimta nya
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

            if(mode == 0) { 
                out.at(x,y) = (g > 255) ? 255 : g;
            }
            else if(mode == 1) { 
                out.at(x,y) = (g > thresholds[0]) ? 0 : 255;
            }
            else {
                int bins = thresholds.size() + 1;
                std::vector<int> levels(bins);
                for(int i=0; i<bins; i++){
                    levels[i] = (255 * i) / (bins - 1);
                }

                int idx = 0;
                while(idx < thresholds.size() && g > thresholds[idx]) idx++;
                out.at(x,y) = levels[idx];
            }
        }
    }
    return out;
}


int main(int argc,char*argv[]){
    int my_rank, comm_sz;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);

    int n;
    std::string inputFile;
    std::string outputFile;
    int mode;
    std::vector<int> thresholds;
    Image img;
    auto t0 = std::chrono::high_resolution_clock::now();
    auto t1 = t0;

    if (my_rank == 0) { // MASTER
        if(argc<4){
            std::cerr<<"Usage: ./main n input.jpg output.jpg > output.txt\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        n = std::stoi(argv[1]);
        inputFile  = argv[2];
        outputFile = argv[3];

        if (n < 0) {
            std::cerr<<"Error: n must be greater than or equal to 0\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        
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
    
    int img_h, img_w;
    if (my_rank == 0) {
        img_h = img.h;
        img_w = img.w;
    }
    
    MPI_Bcast(&img_h, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&img_w, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&mode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
    int thresholds_size;
    if (my_rank == 0) {
        thresholds_size = thresholds.size();
    }
    MPI_Bcast(&thresholds_size, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (my_rank != 0) {
        thresholds.resize(thresholds_size);
    }
    MPI_Bcast(thresholds.data(), thresholds_size, MPI_INT, 0, MPI_COMM_WORLD);


    if (my_rank == 0) { // MASTER
        Image final_img = img;
        auto t2 = std::chrono::high_resolution_clock::now();

        int rows_to_process = img.h > 1 ? img.h - 2 : 0;
        int num_workers = comm_sz > 1 ? comm_sz - 1 : 1;
        int num_of_rows = rows_to_process / num_workers;
        int remainder = rows_to_process % num_workers;
        
        int last = 1;
        for(int i=1; i<comm_sz; i++){
            int core_rows_count = num_of_rows + (i <= remainder ? 1 : 0);
            int start_row = last;
            int end_row = last + core_rows_count - 1;

            unsigned char* send_buf = &img.at(0, start_row - 1);
            int count = (core_rows_count + 2) * img.w;
            MPI_Send(send_buf, count, MPI_UNSIGNED_CHAR, i, 0, MPI_COMM_WORLD);
            last = end_row + 1;
        }

        std::vector<int> recv_cnt(comm_sz);
        std::vector<int> displs(comm_sz);
        int curr_displs = 0;

        for(int i=0; i<comm_sz; i++){
            if (i == 0) {
                recv_cnt[i] = 0;
                displs[i] = 0;
            } else {
                int core_rows_count = num_of_rows + (i <= remainder ? 1 : 0);
                recv_cnt[i] = core_rows_count * img.w;
                displs[i] = curr_displs;
                curr_displs += recv_cnt[i];
            }
        }

        unsigned char* final_recv = &final_img.at(0, 1);
        
        MPI_Gatherv(nullptr, 0, MPI_UNSIGNED_CHAR, final_recv, recv_cnt.data(), displs.data(), MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
        
        // last = 1;
        // for(int i=1; i<comm_sz; i++){
        //     int core_rows_count = num_of_rows + (i <= remainder ? 1 : 0);
        //     int start_row = last;
        //     int count = core_rows_count * img.w;
        //     std::vector<unsigned char> worker_res_buf(count);
        //     MPI_Recv(worker_res_buf.data(), count, MPI_UNSIGNED_CHAR, i, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            
        //     for (int y = 0; y < core_rows_count; y++) {
        //         for (int x = 0; x < img.w; x++) {
        //             int y_final = start_row + y;
        //             final_img.at(x, y_final) = worker_res_buf[y * img.w + x];
        //         }
        //     }
        //     last += core_rows_count;
        // }
        auto t3 = std::chrono::high_resolution_clock::now();
        auto t4 = std::chrono::high_resolution_clock::now();
        saveJPG(final_img, outputFile);
        auto t5 = std::chrono::high_resolution_clock::now();

        auto tInput  = std::chrono::duration_cast<std::chrono::milliseconds>(t1-t0).count();
        auto tProc   = std::chrono::duration_cast<std::chrono::milliseconds>(t3-t2).count();
        auto tOutput = std::chrono::duration_cast<std::chrono::milliseconds>(t5-t4).count();

        std::cout << "================ Sobel Edge Detection ================\n";
        std::cout << "Program Type : Parallel\n";
        std::cout << "------------------------------------------------------\n";
        std::cout << "Mode         : " << mode << "\n";
        if (!thresholds.empty()) {
            std::cout << "Threshold(s) : ";
            for (auto t : thresholds) std::cout << t << " ";
            std::cout << "\n";
        }
        std::cout << "------------------------------------------------------\n";
        std::cout << "Timing (ms)\n";
        std::cout << "  Input        : " << tInput  << "\n";
        std::cout << "  Processing   : " << tProc   << "\n";
        std::cout << "  Output       : " << tOutput << "\n";
        std::cout << "======================================================\n";
    } else { // WORKER
        int num_workers = comm_sz > 1 ? comm_sz - 1 : 1;
        int rows_to_process = img_h > 1 ? img_h - 2 : 0;
        int num_of_rows = rows_to_process / num_workers;
        int remainder = rows_to_process % num_workers;
        int count = num_of_rows + (my_rank <= remainder ? 1 : 0);
        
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
    
    MPI_Finalize();
    return 0;
}