#include <cuda_runtime.h>
#include <cmath>

__global__ void stencil_step(const double* __restrict__ prev,
                             double* __restrict__ next,
                             int H, int W, double dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * W) return;
    int r = idx / W;
    int c = idx % W;
    int up = (r == 0 ? H - 1 : r - 1) * W + c;
    int down = (r == H - 1 ? 0 : r + 1) * W + c;
    int left = r * W + (c == 0 ? W - 1 : c - 1);
    int right = r * W + (c == W - 1 ? 0 : c + 1);
    double center = prev[idx];
    double lap = prev[up] + prev[down] + prev[left] + prev[right] - 4.0 * center;
    double rhs = 0.2 * lap - 0.1 * tanh(center) + 0.05 * sin(center);
    next[idx] = center + dt * rhs;
}

extern "C" int run_stencil(double* a, double* b,
                            int H, int W, int steps, double dt,
                            void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int threads = 256;
    const int blocks = (H * W + threads - 1) / threads;
    for (int t = 0; t < steps; ++t) {
        stencil_step<<<blocks, threads, 0, stream>>>(a, b, H, W, dt);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
        double* tmp = a;
        a = b;
        b = tmp;
    }
    return 0;
}
