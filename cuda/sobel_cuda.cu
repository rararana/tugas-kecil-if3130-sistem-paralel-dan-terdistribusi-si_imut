#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>
#include <string>
#include <opencv2/opencv.hpp>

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
__global__ void sobel_kernel(const unsigned char *in, unsigned char *out, int w, int h, int mode, const int *thresholds, int sizeThresholds) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    int Gx[3][3]={{-1,0,1},{-2,0,2},{-1,0,1}};
    int Gy[3][3]={{1,2,1},{0,0,0},{-1,-2,-1}};

    if (x < 1 || y < 1 || x >= w-1 || y >= h-1) return; //cek apakah di ujung (kalau ujung gausah diproses)

    int sx=0, sy=0;
    for(int ky=-1; ky<=1; ky++)
        for(int kx=-1; kx<=1; kx++){
          int px=in[(y+ky)*w + (x+kx)]; // karena 1 dimensi (akses kek matrix)
          sx += px * Gx[ky+1][kx+1];
          sy += px * Gy[ky+1][kx+1];
        }

    int g = sqrtf((float)(sx*sx + sy*sy));

    if(mode == 0) {
      out[y*w+x] = (g > 255) ? 255 : g;
    }
    else if(mode == 1) {
      out[y*w+x] = (g > thresholds[0]) ? 0 : 255;
    }
    else {
      int idx = 0;
      while(idx < sizeThresholds && g > thresholds[idx]) idx++;
      int bins = sizeThresholds + 1;
      int level = (bins > 1) ? (255 * idx) / (bins - 1) : 0;
      out[y*w+x] = level;
   }
}

#define CHECK(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << " at " << __LINE__ << std::endl; \
        exit(1); \
    } \
}

std::pair<Image, float> sobel_cuda(const Image &in, int mode, const std::vector<int>& thresholds_vec) {
    Image out = {in.w, in.h, std::vector<unsigned char>(in.w * in.h)};

    unsigned char *d_in, *d_out;
    int *d_thresholds = nullptr;
    size_t image_size = in.w * in.h * sizeof(unsigned char);
    size_t thresholds_size = thresholds_vec.size() * sizeof(int);

    CHECK(cudaMalloc((void**)&d_in, image_size));
    CHECK(cudaMalloc((void**)&d_out, image_size));
    if (thresholds_size > 0) CHECK(cudaMalloc((void**)&d_thresholds, thresholds_size));

    // Transfer data ke GPU (tidak dihitung dalam waktu proses GPU)
    CHECK(cudaMemcpy(d_in, in.p.data(), image_size, cudaMemcpyHostToDevice));
    if (thresholds_size > 0) CHECK(cudaMemcpy(d_thresholds, thresholds_vec.data(), thresholds_size, cudaMemcpyHostToDevice));

    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((in.w + threadsPerBlock.x - 1) / threadsPerBlock.x,
                   (in.h + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // Stopwatch GPU (waktu kernel murni)
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));
    sobel_kernel<<<numBlocks, threadsPerBlock>>>(d_in, d_out, in.w, in.h, mode, d_thresholds, thresholds_vec.size());
    CHECK(cudaEventRecord(stop));

    CHECK(cudaGetLastError());
    CHECK(cudaEventSynchronize(stop));

    float kernel_ms = 0;
    CHECK(cudaEventElapsedTime(&kernel_ms, start, stop));

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));

    // Transfer hasil balik ke CPU
    CHECK(cudaMemcpy(out.p.data(), d_out, image_size, cudaMemcpyDeviceToHost));

    CHECK(cudaFree(d_in));
    CHECK(cudaFree(d_out));
    if (thresholds_size > 0) CHECK(cudaFree(d_thresholds));

    return {out, kernel_ms};
}

int main(int argc,char*argv[]){
    if(argc<4){
        std::cerr<<"Usage: ./sobel_cuda n input.jpg output.jpg > output.txt\n";
        return 1;
    }

    int n = std::stoi(argv[1]);
    std::string inputFile  = argv[2];
    std::string outputFile = argv[3];

    if (n < 0) {
        std::cerr<<"Error: n must be greater than or equal to 0\n";
        return 1;
    }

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

    auto t0 = std::chrono::high_resolution_clock::now();
    Image img=loadJPG(inputFile);
    auto t1 = std::chrono::high_resolution_clock::now();

    auto result_pair = sobel_cuda(img, mode, thresholds);
    Image res = result_pair.first;
    float kernel_ms = result_pair.second;

    auto t2 = std::chrono::high_resolution_clock::now();
    saveJPG(res,outputFile);
    auto t3 = std::chrono::high_resolution_clock::now();

    auto tInput  = std::chrono::duration_cast<std::chrono::milliseconds>(t1-t0).count();
    auto tProc_total   = std::chrono::duration_cast<std::chrono::milliseconds>(t2-t1).count();
    auto tOutput = std::chrono::duration_cast<std::chrono::milliseconds>(t3-t2).count();

    std::cout << "================ Sobel Edge Detection (Using CUDA) ================\n";
    std::cout << "Program Type : CUDA\n";
    std::cout << "------------------------------------------------------\n";
    std::cout << "Mode         : " << mode << "\n";
    if (!thresholds.empty()) {
        std::cout << "Threshold(s) : ";
        for (auto t : thresholds) std::cout << t << " ";
        std::cout << "\n";
    }
    std::cout << "------------------------------------------------------\n";
    std::cout << "Timing (ms)\n";
    std::cout << "  Input      : " << tInput  << "\n";
    std::cout << "  Processing (Total Dengan Overhead): " << tProc_total   << "\n";
    std::cout << "  Processing (Proses di Kernel)      : " << kernel_ms << "\n";
    std::cout << "  Output     : " << tOutput << "\n";
    std::cout << "======================================================\n";

    return 0;
}
