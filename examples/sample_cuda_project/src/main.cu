#include <cuda_runtime.h>
#include <cufft.h>
#include <iostream>
#include <signal.h>
#include <thread>

#include "shared_memory.h"
#include "i2c_controller.hpp"

// Global flag for signal handling
volatile sig_atomic_t g_running = 1;

void signal_handler(int signum) {
    g_running = 0;
}

/**
 * @brief Entry point: initializes CUDA FFT pipeline, UDP receiver,
 *        shared memory sync, and I2C control loop.
 */
int main(int argc, char** argv) {
    std::cout << "=== Sample CUDA Project ===" << std::endl;

    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);

    // Initialize shared memory for inter-process communication
    SharedMemory shm;
    if (!shm.init("/sample_shm", 4096)) {
        std::cerr << "Failed to initialize shared memory" << std::endl;
        return -1;
    }

    // Start UDP receiver in a separate thread
    std::thread udp_thread(udp_recv_loop, 12345);
    udp_thread.detach();

    // Main loop: read I2C sensor, process with CUDA FFT, write results
    I2CController i2c("/dev/i2c-1", 0x48);
    float sensor_data[1024];

    while (g_running) {
        i2c.read_sensor_data(sensor_data, 1024);
        run_fft_pipeline(sensor_data, 1024);
    }

    shm.cleanup();
    return 0;
}
