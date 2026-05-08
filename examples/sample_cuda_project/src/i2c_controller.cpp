#include "i2c_controller.hpp"

#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <linux/i2c-dev.h>
#include <cstring>
#include <iostream>
#include <errno.h>

I2CController::I2CController(const std::string& device, uint8_t addr)
    : m_fd(-1), m_addr(addr), m_device(device) {

    m_fd = open(m_device.c_str(), O_RDWR);
    if (m_fd < 0) {
        std::cerr << "[I2C] open(" << m_device << ") failed: "
                  << strerror(errno) << std::endl;
        return;
    }

    if (ioctl(m_fd, I2C_SLAVE, m_addr) < 0) {
        std::cerr << "[I2C] ioctl(I2C_SLAVE, 0x" << std::hex << (int)m_addr
                  << ") failed: " << strerror(errno) << std::dec << std::endl;
        close(m_fd);
        m_fd = -1;
        return;
    }

    std::cout << "[I2C] Connected to " << m_device
              << " addr=0x" << std::hex << (int)m_addr << std::dec << std::endl;
}

I2CController::~I2CController() {
    if (m_fd >= 0) close(m_fd);
}

bool I2CController::read_sensor_data(float* buffer, int count) {
    if (m_fd < 0) return false;

    // I2C sensor returns 2 bytes per sample (16-bit ADC)
    uint8_t raw[2048];
    int bytes_to_read = count * 2;
    if (bytes_to_read > (int)sizeof(raw)) bytes_to_read = sizeof(raw);

    ssize_t n = read(m_fd, raw, bytes_to_read);
    if (n < 0) {
        std::cerr << "[I2C] read() failed: " << strerror(errno) << std::endl;
        return false;
    }

    for (int i = 0; i < n / 2 && i < count; i++) {
        int16_t val = (raw[i * 2] << 8) | raw[i * 2 + 1];
        buffer[i] = val / 32768.0f;  // normalize to [-1.0, 1.0]
    }

    return true;
}

bool I2CController::write_register(uint8_t reg, uint8_t value) {
    if (m_fd < 0) return false;

    uint8_t buf[2] = {reg, value};
    ssize_t n = write(m_fd, buf, 2);
    if (n != 2) {
        std::cerr << "[I2C] write() register failed: " << strerror(errno) << std::endl;
        return false;
    }
    return true;
}
