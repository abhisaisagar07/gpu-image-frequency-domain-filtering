// capstone.cu -- GPU Image Frequency-Domain Filtering and Analysis
//
// Capstone project for the GPU Programming Specialization (Course 4,
// CUDA Advanced Libraries, Johns Hopkins University / Coursera).
//
// The program loads data/Lena.png as a grayscale image and runs a
// GPU pipeline built from the libraries taught in this course:
//   * cuFFT  : 2D forward FFT, low-pass filter in the frequency
//              domain, 2D inverse FFT.
//   * Thrust : sort the filtered pixel intensities and derive
//              min / max / median and a threshold count.
//   * cuBLAS : L2 norm (energy) and dot product (correlation) of the
//              original and filtered images.
//   * NPP    : a 5x5 box blur of the original image, compared against
//              the cuFFT low-pass result (mean absolute difference).
//
// Outputs (written to output/):
//   gray.pgm      - the input image as grayscale
//   filtered.pgm  - the cuFFT low-pass filtered image
//   blurred.pgm   - the NPP box-blurred image
//   results.csv   - dimensions, timings and statistics
// A summary is also printed to stdout.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <sys/stat.h>
#include <png.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <cublas_v2.h>
#include <npp.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sort.h>
#include <thrust/count.h>

#define CHECK_CUDA(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(_e), __FILE__, __LINE__); exit(EXIT_FAILURE); } } while (0)
#define CHECK_CUFFT(call) do { cufftResult _r = (call); if (_r != CUFFT_SUCCESS) { fprintf(stderr, "cuFFT error %d (%s:%d)\n", (int)_r, __FILE__, __LINE__); exit(EXIT_FAILURE); } } while (0)
#define CHECK_CUBLAS(call) do { cublasStatus_t _s = (call); if (_s != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS error %d (%s:%d)\n", (int)_s, __FILE__, __LINE__); exit(EXIT_FAILURE); } } while (0)
#define CHECK_NPP(call) do { NppStatus _s = (call); if (_s != NPP_SUCCESS) { fprintf(stderr, "NPP error %d (%s:%d)\n", (int)_s, __FILE__, __LINE__); exit(EXIT_FAILURE); } } while (0)

// Load a PNG file as a grayscale float image (values 0..255).
static bool loadPngGray(const char *path, std::vector<float> &img, int &W, int &H) {
  FILE *fp = fopen(path, "rb");
  if (!fp) { fprintf(stderr, "Cannot open %s\n", path); return false; }
  unsigned char header[8];
  if (fread(header, 1, 8, fp) != 8 || png_sig_cmp(header, 0, 8)) {
    fprintf(stderr, "%s is not a PNG file\n", path); fclose(fp); return false;
  }
  png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
  if (!png) { fclose(fp); return false; }
  png_infop info = png_create_info_struct(png);
  if (!info) { png_destroy_read_struct(&png, NULL, NULL); fclose(fp); return false; }
  if (setjmp(png_jmpbuf(png))) {
    fprintf(stderr, "libpng error while reading %s\n", path);
    png_destroy_read_struct(&png, &info, NULL); fclose(fp); return false;
  }
  png_init_io(png, fp);
  png_set_sig_bytes(png, 8);
  png_read_info(png, info);
  W = (int)png_get_image_width(png, info);
  H = (int)png_get_image_height(png, info);
  png_byte color = png_get_color_type(png, info);
  png_byte depth = png_get_bit_depth(png, info);
  if (depth == 16) png_set_strip_16(png);
  if (color == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
  if (color == PNG_COLOR_TYPE_GRAY && depth < 8) png_set_expand_gray_1_2_4_to_8(png);
  if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
  if (color == PNG_COLOR_TYPE_GRAY || color == PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(png);
  png_read_update_info(png, info);
  int channels = png_get_channels(png, info);
  size_t rowbytes = png_get_rowbytes(png, info);
  std::vector<unsigned char> raw((size_t)H * rowbytes);
  std::vector<png_bytep> rows(H);
  for (int y = 0; y < H; y++) rows[y] = raw.data() + (size_t)y * rowbytes;
  png_read_image(png, rows.data());
  png_destroy_read_struct(&png, &info, NULL);
  fclose(fp);
  img.resize((size_t)W * H);
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      const unsigned char *px = raw.data() + (size_t)y * rowbytes + (size_t)x * channels;
      float r = px[0], g = channels > 1 ? px[1] : px[0], b = channels > 2 ? px[2] : px[0];
      img[(size_t)y * W + x] = 0.299f * r + 0.587f * g + 0.114f * b;
    }
  }
  return true;
}

// Write a float image (values clamped to 0..255) as a binary PGM (P5).
static bool writePgm(const char *path, const std::vector<float> &img, int W, int H) {
  FILE *fp = fopen(path, "wb");
  if (!fp) { fprintf(stderr, "Cannot write %s\n", path); return false; }
  fprintf(fp, "P5\n%d %d\n255\n", W, H);
  std::vector<unsigned char> row(W);
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      float v = img[(size_t)y * W + x];
      if (v < 0.0f) v = 0.0f;
      if (v > 255.0f) v = 255.0f;
      row[x] = (unsigned char)(v + 0.5f);
    }
    fwrite(row.data(), 1, W, fp);
  }
  fclose(fp);
  return true;
}

// Copy a real float image into a complex array (imaginary part zero).
__global__ void toComplexKernel(const float *in, cufftComplex *out, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) out[i] = make_cuFloatComplex(in[i], 0.0f);
}

// Zero out frequency bins outside the low-pass radius. cuFFT stores DC
// at (0,0); frequencies wrap around the Nyquist frequency, so the
// signed frequency of bin x is x when x <= W/2 and x - W otherwise.
__global__ void lowPassKernel(cufftComplex *F, int W, int H, float radius) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  int fx = (x <= W / 2) ? x : x - W;
  int fy = (y <= H / 2) ? y : y - H;
  float d = sqrtf((float)(fx * fx + fy * fy));
  if (d > radius) F[(size_t)y * W + x] = make_cuFloatComplex(0.0f, 0.0f);
}

// Take the real part of a complex array, scaled by 1/N (cuFFT inverse
// transforms are unnormalised).
__global__ void scaleRealKernel(const cufftComplex *in, float *out, int N, float scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) out[i] = in[i].x * scale;
}

// Predicate for counting bright pixels with Thrust.
struct BrightPixel {
  __host__ __device__ bool operator()(const float &v) const { return v > 128.0f; }
};

static float eventMs(cudaEvent_t start, cudaEvent_t stop) {
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);
  return ms;
}

int main(int argc, char **argv) {
  const char *inPath = argc > 1 ? argv[1] : "data/Lena.png";
  const char *outDir = argc > 2 ? argv[2] : "output";
  mkdir(outDir, 0755);
  int W = 0, H = 0;
  std::vector<float> host;
  if (!loadPngGray(inPath, host, W, H)) return EXIT_FAILURE;
  const int N = W * H;
  printf("Loaded %s: %d x %d (%d pixels)\n", inPath, W, H, N);
  double sum = 0.0, sumsq = 0.0;
  float mn = 255.0f, mx = 0.0f;
  for (int i = 0; i < N; i++) {
    double v = host[i];
    sum += v; sumsq += v * v;
    if (host[i] < mn) mn = host[i];
    if (host[i] > mx) mx = host[i];
  }
  double mean = sum / N;
  double var = sumsq / N - mean * mean;
  printf("Input stats (CPU): mean=%.3f stddev=%.3f min=%.1f max=%.1f\n", mean, sqrt(var), mn, mx);
  int device = 0;
  cudaDeviceProp prop;
  CHECK_CUDA(cudaGetDeviceProperties(&prop, device));
  printf("GPU: %s, compute capability %d.%d\n", prop.name, prop.major, prop.minor);
  float *d_img = NULL, *d_filt = NULL, *d_blur = NULL;
  cufftComplex *d_fft = NULL;
  CHECK_CUDA(cudaMalloc(&d_img, (size_t)N * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_filt, (size_t)N * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_blur, (size_t)N * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_fft, (size_t)N * sizeof(cufftComplex)));
  CHECK_CUDA(cudaMemcpy(d_img, host.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
  cudaEvent_t ev0, ev1, ev2, ev3, ev4;
  CHECK_CUDA(cudaEventCreate(&ev0));
  CHECK_CUDA(cudaEventCreate(&ev1));
  CHECK_CUDA(cudaEventCreate(&ev2));
  CHECK_CUDA(cudaEventCreate(&ev3));
  CHECK_CUDA(cudaEventCreate(&ev4));
  int threads = 256;
  int blocks = (N + threads - 1) / threads;
  toComplexKernel<<<blocks, threads>>>(d_img, d_fft, N);
  CHECK_CUDA(cudaGetLastError());
  cufftHandle plan;
  CHECK_CUFFT(cufftPlan2d(&plan, H, W, CUFFT_C2C));
  CHECK_CUDA(cudaEventRecord(ev0));
  CHECK_CUFFT(cufftExecC2C(plan, d_fft, d_fft, CUFFT_FORWARD));
  CHECK_CUDA(cudaEventRecord(ev1));
  float radius = (float)std::min(W, H) / 8.0f;
  dim3 blk(16, 16), grd((W + 15) / 16, (H + 15) / 16);
  lowPassKernel<<<grd, blk>>>(d_fft, W, H, radius);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaEventRecord(ev2));
  CHECK_CUFFT(cufftExecC2C(plan, d_fft, d_fft, CUFFT_INVERSE));
  CHECK_CUDA(cudaEventRecord(ev3));
  scaleRealKernel<<<blocks, threads>>>(d_fft, d_filt, N, 1.0f / (float)N);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaEventSynchronize(ev3));
  float fftFwdMs = eventMs(ev0, ev1);
  float filterMs = eventMs(ev1, ev2);
  float fftInvMs = eventMs(ev2, ev3);
  printf("cuFFT: forward=%.3f ms, low-pass (radius %.1f)=%.3f ms, inverse=%.3f ms\n", fftFwdMs, radius, filterMs, fftInvMs);
  // --- Thrust analysis of the filtered image ---
  CHECK_CUDA(cudaEventRecord(ev0));
  thrust::device_vector<float> d_sorted(d_filt, d_filt + N);
  thrust::sort(d_sorted.begin(), d_sorted.end());
  float tmin = d_sorted[0];
  float tmax = d_sorted[N - 1];
  float tmed = d_sorted[N / 2];
  int bright = (int)thrust::count_if(d_sorted.begin(), d_sorted.end(), BrightPixel());
  CHECK_CUDA(cudaEventRecord(ev1));
  CHECK_CUDA(cudaEventSynchronize(ev1));
  float thrustMs = eventMs(ev0, ev1);
  printf("Thrust (filtered image): min=%.1f max=%.1f median=%.1f pixels>128=%d (sort+count %.3f ms)\n", tmin, tmax, tmed, bright, thrustMs);
  // --- cuBLAS: energy (L2 norm) and correlation (dot product) ---
  cublasHandle_t blas;
  CHECK_CUBLAS(cublasCreate(&blas));
  CHECK_CUDA(cudaEventRecord(ev0));
  float normOrig = 0.0f, normFilt = 0.0f, dot = 0.0f;
  CHECK_CUBLAS(cublasSnrm2(blas, N, d_img, 1, &normOrig));
  CHECK_CUBLAS(cublasSnrm2(blas, N, d_filt, 1, &normFilt));
  CHECK_CUBLAS(cublasSdot(blas, N, d_img, 1, d_filt, 1, &dot));
  CHECK_CUDA(cudaEventRecord(ev1));
  CHECK_CUDA(cudaEventSynchronize(ev1));
  float blasMs = eventMs(ev0, ev1);
  printf("cuBLAS: ||original||=%.1f ||filtered||=%.1f dot(orig, filt)=%.1f (%.3f ms)\n", normOrig, normFilt, dot, blasMs);
  // --- NPP 5x5 box blur of the original image, for comparison ---
  NppiSize roi = {W, H};
  NppiPoint anchor = {2, 2};
    NppiSize maskSize = {5, 5};
  CHECK_CUDA(cudaEventRecord(ev0));
  CHECK_NPP(nppiFilterBox_32f_C1R(d_img, W * (int)sizeof(float), d_blur, W * (int)sizeof(float), roi, maskSize, anchor));
  CHECK_CUDA(cudaEventRecord(ev1));
  CHECK_CUDA(cudaEventSynchronize(ev1));
  float nppMs = eventMs(ev0, ev1);
  printf("NPP box blur (5x5): %.3f ms\n", nppMs);
  // --- Copy results back and write outputs ---
  std::vector<float> filt(N), blur(N);
  CHECK_CUDA(cudaMemcpy(filt.data(), d_filt, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(blur.data(), d_blur, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
  double mad = 0.0;
  for (int i = 0; i < N; i++) mad += fabs((double)filt[i] - (double)blur[i]);
  mad /= N;
  printf("Mean absolute difference (cuFFT low-pass vs NPP box blur): %.3f\n", mad);
  std::string grayPath = std::string(outDir) + "/gray.pgm";
  std::string filtPath = std::string(outDir) + "/filtered.pgm";
  std::string blurPath = std::string(outDir) + "/blurred.pgm";
  std::string csvPath = std::string(outDir) + "/results.csv";
  writePgm(grayPath.c_str(), host, W, H);
  writePgm(filtPath.c_str(), filt, W, H);
  writePgm(blurPath.c_str(), blur, W, H);
  FILE *csv = fopen(csvPath.c_str(), "w");
  if (csv) {
    fprintf(csv, "metric,value\n");
    fprintf(csv, "width,%d\nheight,%d\npixels,%d\n", W, H, N);
    fprintf(csv, "input_mean,%.3f\ninput_stddev,%.3f\ninput_min,%.1f\ninput_max,%.1f\n", mean, sqrt(var), mn, mx);
    fprintf(csv, "lowpass_radius,%.1f\n", radius);
    fprintf(csv, "fft_forward_ms,%.3f\nlowpass_ms,%.3f\nfft_inverse_ms,%.3f\n", fftFwdMs, filterMs, fftInvMs);
    fprintf(csv, "filtered_min,%.1f\nfiltered_max,%.1f\nfiltered_median,%.1f\nfiltered_pixels_above_128,%d\n", tmin, tmax, tmed, bright);
    fprintf(csv, "thrust_sort_count_ms,%.3f\n", thrustMs);
    fprintf(csv, "norm_original,%.1f\nnorm_filtered,%.1f\ndot_original_filtered,%.1f\n", normOrig, normFilt, dot);
    fprintf(csv, "cublas_ms,%.3f\n", blasMs);
    fprintf(csv, "npp_box_blur_ms,%.3f\n", nppMs);
    fprintf(csv, "mean_abs_diff_fft_vs_npp,%.3f\n", mad);
    fclose(csv);
  }
  printf("Wrote %s, %s, %s and %s\n", grayPath.c_str(), filtPath.c_str(), blurPath.c_str(), csvPath.c_str());
  CHECK_CUFFT(cufftDestroy(plan));
  CHECK_CUBLAS(cublasDestroy(blas));
  CHECK_CUDA(cudaFree(d_img));
  CHECK_CUDA(cudaFree(d_filt));
  CHECK_CUDA(cudaFree(d_blur));
  CHECK_CUDA(cudaFree(d_fft));
  CHECK_CUDA(cudaEventDestroy(ev0));
  CHECK_CUDA(cudaEventDestroy(ev1));
  CHECK_CUDA(cudaEventDestroy(ev2));
  CHECK_CUDA(cudaEventDestroy(ev3));
  CHECK_CUDA(cudaEventDestroy(ev4));
  printf("Capstone pipeline finished successfully.\n");
  return EXIT_SUCCESS;
}
