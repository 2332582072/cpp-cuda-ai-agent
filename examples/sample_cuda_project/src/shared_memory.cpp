#include "shared_memory.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <iostream>
#include <errno.h>

SharedMemory::SharedMemory()
    : m_fd(-1), m_ptr(MAP_FAILED), m_size(0),
      m_sem_producer(SEM_FAILED), m_sem_consumer(SEM_FAILED) {
    memset(m_name, 0, sizeof(m_name));
}

SharedMemory::~SharedMemory() {
    cleanup();
}

bool SharedMemory::init(const char* name, size_t size) {
    strncpy(m_name, name, SHM_MAX_NAME_LEN - 1);
    m_size = size;

    m_fd = shm_open(m_name, O_CREAT | O_RDWR, 0666);
    if (m_fd < 0) {
        std::cerr << "[SHM] shm_open failed: " << strerror(errno) << std::endl;
        return false;
    }

    if (ftruncate(m_fd, m_size) < 0) {
        std::cerr << "[SHM] ftruncate failed: " << strerror(errno) << std::endl;
        return false;
    }

    m_ptr = mmap(nullptr, m_size, PROT_READ | PROT_WRITE, MAP_SHARED, m_fd, 0);
    if (m_ptr == MAP_FAILED) {
        std::cerr << "[SHM] mmap failed: " << strerror(errno) << std::endl;
        return false;
    }

    // Open named semaphores for producer-consumer synchronization
    char sem_prod_name[SHM_MAX_NAME_LEN + 16];
    char sem_cons_name[SHM_MAX_NAME_LEN + 16];
    snprintf(sem_prod_name, sizeof(sem_prod_name), "%s_prod", m_name);
    snprintf(sem_cons_name, sizeof(sem_cons_name), "%s_cons", m_name);

    m_sem_producer = sem_open(sem_prod_name, O_CREAT, 0666, 0);
    m_sem_consumer = sem_open(sem_cons_name, O_CREAT, 0666, 1);

    if (m_sem_producer == SEM_FAILED || m_sem_consumer == SEM_FAILED) {
        std::cerr << "[SHM] sem_open failed: " << strerror(errno) << std::endl;
        return false;
    }

    std::cout << "[SHM] Initialized '" << m_name << "' size=" << m_size << " bytes" << std::endl;
    return true;
}

bool SharedMemory::write(const void* data, size_t size) {
    if (size > m_size) return false;

    sem_wait(m_sem_consumer);       // wait until buffer is free
    memcpy(m_ptr, data, size);
    sem_post(m_sem_producer);       // signal data ready
    return true;
}

bool SharedMemory::read(void* data, size_t size) {
    if (size > m_size) return false;

    sem_wait(m_sem_producer);       // wait until data is ready
    memcpy(data, m_ptr, size);
    sem_post(m_sem_consumer);       // signal buffer free
    return true;
}

void SharedMemory::cleanup() {
    if (m_ptr != MAP_FAILED) {
        munmap(m_ptr, m_size);
        m_ptr = MAP_FAILED;
    }
    if (m_fd >= 0) {
        close(m_fd);
        m_fd = -1;
    }
    if (m_sem_producer != SEM_FAILED) {
        sem_close(m_sem_producer);
        m_sem_producer = SEM_FAILED;
    }
    if (m_sem_consumer != SEM_FAILED) {
        sem_close(m_sem_consumer);
        m_sem_consumer = SEM_FAILED;
    }
    if (m_name[0] != '\0') {
        shm_unlink(m_name);
    }
}
