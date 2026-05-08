#include <cuda_runtime.h>
#include <cufft.h>
#include <iostream>
#include <vector>

// ---------------------------------------------------------------------------
// CUDA FFT Pipeline
// ---------------------------------------------------------------------------

#define CUFFT_CALL(call)                                               \
    do {                                                               \
        cufftResult _status = call;                                    \
        if (_status != CUFFT_SUCCESS) {                                \
            std::cerr << "cuFFT error: " << _status << " at "          \
                      << __FILE__ << ":" << __LINE__ << std::endl;     \
            return false;                                              \
        }                                                              \
    } while (0)

/**
 * @brief CUDA kernel: apply a Hann window to the input signal.
 */
__global__ void apply_hann_window_kernel(cufftComplex* data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float w = 0.5f * (1.0f - cosf(2.0f * M_PI * idx / (N - 1)));
        data[idx].x *= w;
        data[idx].y *= w;
    }
}

/**
 * @brief Host-side wrapper to apply Hann window.
 */
bool apply_window(cufftComplex* d_data, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    apply_hann_window_kernel<<<blocks, threads>>>(d_data, N);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA kernel error: " << cudaGetErrorString(err) << std::endl;
        return false;
    }
    return true;
}

/**
 * @brief Runs the full CUDA FFT pipeline on a batch of float data.
 *
 * Flow: CPU → GPU memcpy → Hann window → cuFFT → GPU → CPU memcpy
 *
 * @param data       Input signal data (float array, size N).
 * @param N          Number of samples.
 * @return true      Pipeline completed successfully.
 * @return false     An error occurred in CUDA or cuFFT.
 */
bool run_fft_pipeline(const float* data, int N) {
    cufftHandle plan;
    cufftComplex* d_data = nullptr;
    cufftComplex* h_result = nullptr;

    // Allocate GPU memory
    cudaMalloc((void**)&d_data, sizeof(cufftComplex) * N);
    h_result = new cufftComplex[N];

    // Copy data CPU → GPU (real → complex)
    for (int i = 0; i < N; i++) {
        h_result[i].x = data[i];
        h_result[i].y = 0.0f;
    }
    cudaMemcpy(d_data, h_result, sizeof(cufftComplex) * N, cudaMemcpyHostToDevice);

    // Apply windowing
    if (!apply_window(d_data, N)) {
        cudaFree(d_data);
        delete[] h_result;
        return false;
    }

    // Create cuFFT plan and execute forward FFT
    CUFFT_CALL(cufftPlan1d(&plan, N, CUFFT_C2C, 1));
    CUFFT_CALL(cufftExecC2C(plan, d_data, d_data, CUFFT_FORWARD));
    CUFFT_CALL(cufftDestroy(plan));

    // Copy result GPU → CPU
    cudaMemcpy(h_result, d_data, sizeof(cufftComplex) * N, cudaMemcpyDeviceToHost);

    // Print magnitude of first 10 bins for demo
    std::cout << "FFT Magnitude (first 10 bins):" << std::endl;
    for (int i = 0; i < 10 && i < N; i++) {
        float mag = sqrtf(h_result[i].x * h_result[i].x + h_result[i].y * h_result[i].y);
        std::cout << "  bin[" << i << "] = " << mag << std::endl;
    }

    // Cleanup
    cudaFree(d_data);
    delete[] h_result;
    return true;
}
