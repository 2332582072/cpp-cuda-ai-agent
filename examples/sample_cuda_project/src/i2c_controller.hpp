#pragma once

#include <cstdint>
#include <string>

// ---------------------------------------------------------------------------
// I2C Device Controller (Linux i2c-dev)
// ---------------------------------------------------------------------------

/**
 * @class I2CController
 * @brief  Controls an I2C slave device via /dev/i2c-N on Linux.
 */
class I2CController {
public:
    /**
     * @param device  I2C bus path (e.g., "/dev/i2c-1").
     * @param addr    7-bit I2C slave address.
     */
    I2CController(const std::string& device, uint8_t addr);
    ~I2CController();

    /**
     * @brief Read a block of sensor data from the I2C device.
     * @param buffer  Destination buffer (float).
     * @param count   Number of float values to read.
     * @return true on success.
     */
    bool read_sensor_data(float* buffer, int count);

    /**
     * @brief Write a configuration register on the I2C device.
     * @param reg    Register address.
     * @param value  Value to write.
     * @return true on success.
     */
    bool write_register(uint8_t reg, uint8_t value);

private:
    int       m_fd;
    uint8_t   m_addr;
    std::string m_device;
};
