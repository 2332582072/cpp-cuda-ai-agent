#pragma once

#include <semaphore.h>
#include <cstddef>

// ---------------------------------------------------------------------------
// POSIX Shared Memory + Semaphore synchronization
// ---------------------------------------------------------------------------

#define SHM_MAX_NAME_LEN 128

/**
 * @class SharedMemory
 * @brief  Manages POSIX shared memory segment and semaphore for
 *         inter-process synchronization.
 */
class SharedMemory {
public:
    SharedMemory();
    ~SharedMemory();

    /**
     * @brief Create or open a shared memory segment.
     * @param name  Unique name (e.g., "/my_shm").
     * @param size  Size in bytes.
     * @return true on success.
     */
    bool init(const char* name, size_t size);

    /**
     * @brief Write data into the shared memory segment.
     * @param data  Source buffer.
     * @param size  Bytes to write.
     * @return true on success.
     */
    bool write(const void* data, size_t size);

    /**
     * @brief Read data from the shared memory segment.
     * @param data  Destination buffer.
     * @param size  Bytes to read.
     * @return true on success.
     */
    bool read(void* data, size_t size);

    /**
     * @brief Unlink and release resources.
     */
    void cleanup();

private:
    int    m_fd;
    void*  m_ptr;
    size_t m_size;
    sem_t* m_sem_producer;   // signals data is ready
    sem_t* m_sem_consumer;   // signals buffer is free
    char   m_name[SHM_MAX_NAME_LEN];
};
