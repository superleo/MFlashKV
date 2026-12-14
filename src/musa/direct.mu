#include "host_internal.hpp"
#include "p2pio.hpp"
#include <musa_runtime.h>
#include <cstdio>
#include <fcntl.h>
#include <new>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mflashkv::musa::detail {
inline constexpr unsigned kMaxQueues = 8;
struct LocalController {
    int gpu, fd = -1;
    Prepare prep{};
    void *bar{}, *doorbells{};
    size_t bytes{};
    bool registered{}, prepared{}, release_failed{};
    unsigned refs{};
    // The driver pins every queue until the controller-wide RELEASE.
    void* raw[kMaxQueues][4]{};
    LinkResources resources[kMaxQueues]{};
};

static int prepare(LocalController& c, const LocalLinkOptions& o, unsigned count) {
    FILE* allowlist = std::fopen("/sys/module/musa_p2pio/parameters/sbdf", "r");
    if (!allowlist)
        return -EPERM;
    unsigned allowed = 0;
    const bool matches = std::fscanf(allowlist, "%u", &allowed) == 1 && allowed == o.index;
    std::fclose(allowlist);
    if (!matches)
        return -EPERM;
    c.fd = open(o.target_device, O_RDWR | O_CLOEXEC);
    if (c.fd < 0)
        return -errno;
    auto& p = c.prep;
    p.sbdf = o.index;
    p.depth = o.depth;
    if (ioctl(c.fd, kPrepare, &p))
        return -errno;
    c.prepared = true;
    if (p.sbdf != o.index || p.block_size != kBlockBytes || !p.nsze || !p.nsid || p.depth != o.depth ||
        p.qid != o.qid || p.dstrd > 15)
        return -ENOTSUP;
    if (o.first_block >= p.nsze || o.block_count > p.nsze - o.first_block)
        return -EINVAL;

    char path[96];
    std::snprintf(path, sizeof path, "/sys/bus/pci/devices/%04x:%02x:%02x.%u/resource0", o.index >> 16,
                  (o.index >> 8) & 0xff, (o.index >> 3) & 0x1f, o.index & 7);
    const int barfd = open(path, O_RDWR | O_SYNC | O_CLOEXEC);
    if (barfd < 0)
        return -errno;
    struct stat st{};
    const uint64_t end = kBlockBytes + (((2ull * (p.qid + count - 1) + 1) << p.dstrd) + 1) * 4;
    int rc = 0;
    if (fstat(barfd, &st))
        rc = -errno;
    else if (st.st_size <= 0 || end > uint64_t(st.st_size))
        rc = -ENOTSUP;
    else {
        c.bytes = st.st_size;
        void* bar = mmap(nullptr, c.bytes, PROT_READ | PROT_WRITE, MAP_SHARED, barfd, 0);
        if (bar == MAP_FAILED)
            rc = -errno;
        else
            c.bar = bar;
    }
    close(barfd);
    if (rc)
        return rc;
    if (musaHostRegister(c.bar, c.bytes, musaHostRegisterMapped | musaHostRegisterIoMemory) != musaSuccess)
        return -EIO;
    c.registered = true;
    return musaHostGetDevicePointer(&c.doorbells, c.bar, 0) == musaSuccess ? 0 : -EIO;
}

// VERIFY checks that the GPU wrote each mapping's nonce to every page.
static __global__ void seal(Map m) {
    const unsigned i = blockIdx.x;
    auto* words = reinterpret_cast<uint64_t*>(m.va[i]);
    for (unsigned j = threadIdx.x; j < m.len[i] / sizeof(uint64_t); j += blockDim.x)
        words[j] = j % (kBlockBytes / sizeof(uint64_t)) == 0 ? m.nonce[i] : 0;
    __threadfence_system();
}

static int setup_queue(IoLink& link, const LocalLinkOptions& o, unsigned i, bool read_only) {
    auto& r = *link.resources;
    auto& c = *r.controller;
    const auto& p = c.prep;
    Map m{};
    m.qid = p.qid + i;
    m.n = 1;
    m.len[0] = p.depth * sizeof(nvme::Command);
    m.len[1] = p.depth * sizeof(nvme::Completion);
    m.len[2] = m.len[3] = p.depth * kBlockBytes; // required PRP pool and payload slots
    for (unsigned j = 0; j < 4; ++j) {
        auto& raw = c.raw[i][j];
        if (musaMalloc(&raw, m.len[j] + kBlockBytes - 1) != musaSuccess)
            return -ENOMEM;
        m.va[j] = (uintptr_t(raw) + kBlockBytes - 1) & ~uintptr_t(kBlockBytes - 1);
    }
    if (ioctl(c.fd, kMap, &m))
        return -errno;
    seal<<<4, 256>>>(m);
    if (musaGetLastError() != musaSuccess || musaDeviceSynchronize() != musaSuccess)
        return -EIO;
    Verify v{};
    v.qid = m.qid;
    if (ioctl(c.fd, kVerify, &v))
        return -errno;
    if (v.lost || v.warm_status || v.admin_status[0] || v.admin_status[1] || v.head >= p.depth ||
        v.head != v.tail || v.phase > 1 || !m.iova[3] || m.iova[3] % kBlockBytes ||
        m.iova[3] > UINT64_MAX - m.len[3])
        return -EIO;

    DeviceLink d{};
    d.transport = LinkTransport::Local;
    d.read_only = read_only;
    d.timeout_ticks = (o.timeout_ns * o.ticks_per_us + 999) / 1000;
    d.link_id = (uint64_t(o.index) << 32) | m.qid;
    d.ssd_id = o.index;
    d.qid = m.qid;
    d.nsid = p.nsid;
    d.lbas = 1;
    d.depth = p.depth;
    d.first = o.first_block;
    d.blocks = o.block_count ? o.block_count : p.nsze - d.first;
    d.head = v.head;
    d.tail = v.tail;
    d.phase = v.phase;
    const auto db = uintptr_t(c.doorbells) + kBlockBytes;
    const uint64_t stride = 4ull << p.dstrd;
    d.sq = {m.va[0], 0, uint32_t(m.len[0])};
    d.cq = {m.va[1], 0, uint32_t(m.len[1])};
    d.data = {m.va[3], 0, uint32_t(m.len[3])};
    d.sqdb = {db + 2 * d.qid * stride, 0, 4};
    d.cqdb = {d.sqdb.addr + stride, 0, 4};
    link.remote.nvme = {o.index, p.nsid, d.qid, kBlockBytes, p.nsze, p.depth, p.depth, d.first, d.blocks};
    auto& memory = link.remote.memory;
    memory = {d.sq, d.cq, d.data, d.sqdb, d.cqdb};
    memory.buffer_kind = MFLASHKV_BUFFER_HBM;
    for (unsigned j = 0; j < p.depth; ++j)
        memory.data_dma[j] = m.iova[3] + j * kBlockBytes;
    if (musaMalloc(&r.local, sizeof(LocalStorage)) != musaSuccess ||
        musaMalloc(&r.device, sizeof(d)) != musaSuccess)
        return -ENOMEM;
    d.local = r.local;
    d.dma = r.local->dma;
    if (musaMemset(r.local, 0, sizeof(LocalStorage)) != musaSuccess ||
        musaMemcpy(r.local->dma, memory.data_dma, p.depth * sizeof(uint64_t), musaMemcpyHostToDevice) !=
            musaSuccess ||
        musaMemcpy(r.device, &d, sizeof(d), musaMemcpyHostToDevice) != musaSuccess ||
        musaStreamSynchronize(nullptr) != musaSuccess)
        return -EIO;
    link.local.storage = r.local;
    link.device = r.device;
    link.link_id = d.link_id;
    r.lifecycle = LinkLifecycle::Ready;
    return 0;
}

static int release(LocalController& c) {
    if (c.release_failed)
        return kProcessExitRequired;
    if (c.registered && musaHostUnregister(c.bar) != musaSuccess)
        return -EIO;
    c.registered = false;
    if (c.bar && munmap(c.bar, c.bytes))
        return -errno;
    c.bar = nullptr;
    // Even a failed RELEASE can clear driver ownership. Never retry it or
    // free the DMA allocations without proof the controller stopped.
    if (c.prepared && ioctl(c.fd, kRelease)) {
        c.release_failed = true;
        return kProcessExitRequired;
    }
    c.prepared = false;
    if (c.fd >= 0)
        close(c.fd);
    c.fd = -1;
    for (auto& queue : c.raw)
        for (auto& raw : queue) {
            if (raw && musaFree(raw) != musaSuccess)
                return -EIO;
            raw = nullptr;
        }
    return 0;
}

int close_local_link(IoLink* link) {
    auto& r = *link->resources;
    auto* c = r.controller;
    r.lifecycle = LinkLifecycle::Closing;
    if (musaSetDevice(c->gpu) != musaSuccess || musaDeviceSynchronize() != musaSuccess)
        return kProcessExitRequired;
    if (r.device && musaFree(r.device) != musaSuccess)
        return -EIO;
    r.device = link->device = nullptr;
    if (r.local && musaFree(r.local) != musaSuccess)
        return -EIO;
    r.local = nullptr;
    link->local = {};
    if (c->refs == 1)
        if (int rc = release(*c))
            return rc;
    link->remote = {};
    link->resources = nullptr;
    link->link_id = 0;
    link->transport = LinkTransport::None;
    if (!--c->refs)
        delete c;
    return 0;
}
} // namespace mflashkv::musa::detail

namespace mflashkv::musa {
int open_local_links(const LocalLinkOptions& o, IoLink* links, uint32_t count) {
    if (!links || !count || count > detail::kMaxQueues || !o.index || !o.target_device || !*o.target_device ||
        !o.qid || o.qid > 65536u - count || !valid_queue_depth(o.depth) || !o.ticks_per_us || !o.timeout_ns ||
        o.timeout_ns > (UINT64_MAX - 999) / o.ticks_per_us || o.gpu < 0)
        return -EINVAL;
    for (unsigned i = 0; i < count; ++i)
        if (links[i].resources || links[i].context || links[i].transport != LinkTransport::None)
            return -EINVAL;
    if (musaSetDevice(o.gpu) != musaSuccess)
        return -ENODEV;
    musaDeviceProp gpu{};
    if (musaGetDeviceProperties(&gpu, o.gpu) != musaSuccess)
        return -EIO;
    if (gpu.major != 3 || gpu.minor != 1)
        return -ENOTSUP;
    auto* c = new (std::nothrow) detail::LocalController{};
    if (!c)
        return -ENOMEM;
    c->gpu = o.gpu;
    c->refs = count;
    for (unsigned i = 0; i < count; ++i) {
        links[i].transport = LinkTransport::Local;
        links[i].resources = &c->resources[i];
        c->resources[i].controller = c;
        c->resources[i].lifecycle = LinkLifecycle::Prepared;
    }
    int rc = detail::prepare(*c, o, count);
    for (unsigned i = 0; !rc && i < count; ++i)
        rc = detail::setup_queue(links[i], o, i, count > 1);
    if (rc)
        for (unsigned i = 0; i < count; ++i)
            if (int cleanup = close_link(&links[i]))
                return cleanup;
    return rc;
}

int open_local_link(const LocalLinkOptions& o, IoLink* link) {
    return open_local_links(o, link, 1);
}
} // namespace mflashkv::musa
