#include <iostream>
#include <cstring>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <pthread.h>
#include <errno.h>

// ---------------------------------------------------------------------------
// UDP Receiver
// ---------------------------------------------------------------------------

static volatile int g_udp_running = 1;
static pthread_mutex_t g_data_mutex = PTHREAD_MUTEX_INITIALIZER;
static float g_shared_buffer[4096];

/**
 * @brief UDP receive loop — binds to a port and continuously receives
 *        float data packets into a shared buffer protected by a mutex.
 *
 * @param port  UDP port to listen on.
 */
void udp_recv_loop(int port) {
    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock < 0) {
        std::cerr << "[UDP] socket() failed: " << strerror(errno) << std::endl;
        return;
    }

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = INADDR_ANY;

    if (bind(sock, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        std::cerr << "[UDP] bind() failed: " << strerror(errno) << std::endl;
        close(sock);
        return;
    }

    std::cout << "[UDP] Listening on port " << port << std::endl;

    float recv_buffer[1024];
    struct sockaddr_in client_addr;
    socklen_t client_len = sizeof(client_addr);

    while (g_udp_running) {
        ssize_t n = recvfrom(sock, recv_buffer, sizeof(recv_buffer), 0,
                             (struct sockaddr*)&client_addr, &client_len);
        if (n < 0) {
            if (errno == EINTR) continue;
            std::cerr << "[UDP] recvfrom() error: " << strerror(errno) << std::endl;
            break;
        }

        int num_floats = n / sizeof(float);

        pthread_mutex_lock(&g_data_mutex);
        memcpy(g_shared_buffer, recv_buffer, n);
        pthread_mutex_unlock(&g_data_mutex);

        std::cout << "[UDP] Received " << num_floats << " floats from "
                  << inet_ntoa(client_addr.sin_addr) << ":" << ntohs(client_addr.sin_port)
                  << std::endl;
    }

    close(sock);
    std::cout << "[UDP] Receiver stopped." << std::endl;
}

/**
 * @brief Signal the UDP receiver to stop.
 */
void udp_stop() {
    g_udp_running = 0;
}
