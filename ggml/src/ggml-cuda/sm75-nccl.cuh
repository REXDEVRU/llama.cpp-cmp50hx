// Optional Linux TP3 setup. Included only for CUDA 13+ with NCCL.
#pragma once

#include <linux/mempolicy.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <condition_variable>
#include <mutex>

#if defined(SYS_get_mempolicy) && defined(SYS_set_mempolicy)
static bool ggml_cuda_nccl_tp3_masks(const int * devices, unsigned long * masks) {
    int policy = -1;
    unsigned long allowed = 0;
    constexpr unsigned long bits = sizeof(allowed) * 8;
    if (syscall(SYS_get_mempolicy, &policy, nullptr, 0UL, nullptr, 0UL) != 0 || policy != MPOL_DEFAULT ||
        syscall(SYS_get_mempolicy, nullptr, &allowed, bits, nullptr, MPOL_F_MEMS_ALLOWED) != 0 || allowed != 3UL) {
        return false;
    }
    unsigned long used = 0;
    for (int i = 0; i < 3; ++i) {
        int node = -1;
        if (cudaDeviceGetAttribute(&node, cudaDevAttrHostNumaId, devices[i]) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (node != 0 && node != 1) {
            return false;
        }
        masks[i] = 1UL << node;
        used |= masks[i];
    }
    return used == allowed;
}
#endif

// Keep the model loader's memory policy intact. Initialize each rank on a
// temporary thread so its NCCL proxy inherits the device's host NUMA node.
// The proxy can allocate shared memory long after ncclCommInitRank returns.
static bool ggml_cuda_nccl_local_tp3(ncclComm_t * comms, const int * devices) {
#if defined(SYS_get_mempolicy) && defined(SYS_set_mempolicy)
    struct group {
        ncclUniqueId id;
        std::mutex lock;
        std::condition_variable cv;
        int ready = 0;
        bool cancel = false;
    } g;
    struct task {
        group * state;
        int rank;
        int device;
        unsigned long mask;
        ncclComm_t comm;
    } tasks[3] = {};

    unsigned long masks[3];
    if (!ggml_cuda_nccl_tp3_masks(devices, masks) || ncclGetUniqueId(&g.id) != ncclSuccess) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        tasks[i] = { &g, i, devices[i], masks[i], nullptr };
    }

    auto init = [](void * ptr) -> void * {
        auto & t = *static_cast<task *>(ptr);
        auto & s = *t.state;
        const bool ok = cudaSetDevice(t.device) == cudaSuccess &&
            syscall(SYS_set_mempolicy, MPOL_BIND, &t.mask, sizeof(t.mask) * 8UL) == 0;
        {
            // No rank may enter the collective if another thread failed
            // to start, select its device or set the requested policy.
            std::unique_lock<std::mutex> guard(s.lock);
            ++s.ready;
            s.cancel = s.cancel || !ok;
            s.cv.notify_all();
            s.cv.wait(guard, [&s] { return s.cancel || s.ready == 3; });
            if (s.cancel) {
                return nullptr;
            }
        }
        // Once inside blocking NCCL init, a peer can already be waiting
        // for this rank. Report failure in this worker, before any join.
        NCCL_CHECK(ncclCommInitRank(&t.comm, 3, s.id, t.rank));
        return nullptr;
    };
    pthread_t workers[3];
    int started = 0;
    for (; started < 3; ++started) {
        if (pthread_create(&workers[started], nullptr, init, &tasks[started]) != 0) {
            std::lock_guard<std::mutex> guard(g.lock);
            g.cancel = true;
            g.cv.notify_all();
            break;
        }
    }
    for (int i = 0; i < started; ++i) {
        const int joined = pthread_join(workers[i], nullptr);
        GGML_ASSERT(joined == 0);
    }
    if (g.cancel) {
        return false;
    }
    for (const auto & t : tasks) {
        comms[t.rank] = t.comm;
    }
    return true;
#else
    (void) comms;
    (void) devices;
    return false;
#endif
}
