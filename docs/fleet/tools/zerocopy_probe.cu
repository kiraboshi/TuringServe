// Standalone 5-second go/no-go microbenchmark for A2 Zero-Copy Pinned Miss Fallback on sm_75.
// Build (when CPU/GPU window is free):
//   nvcc -O3 -arch=sm_75 zerocopy_probe.cu -o zerocopy_probe
// Run (when GPU is idle, pass Shard 1 GGUF to test mmap + cudaHostRegisterReadOnly|Mapped):
//   ./zerocopy_probe /home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/TuringServe/models/Qwen4-35B-A3B-UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        return 1; \
    } \
} while (0)

// Simulates Qwen4 MMVQ memory read pattern across 8 selected experts per launch:
// - IQ3_XXS: 512 rows x 8 blocks x 98 B (401,408 B), 32 lanes reading 16-byte chunks (int2 + aux32)
// - IQ4_XS: 2048 rows x 2 blocks x 136 B (557,056 B), 32 lanes reading 16-byte chunks
// Each warp checks L2-resident d_slot_map[expert]: >=0 reads VRAM cache, <0 reads zero-copy mapped host.
__global__ void mmvq_read_probe(
        uint32_t * __restrict__ vram_pool,
        const uint32_t * __restrict__ host_mapped,
        const int32_t  * __restrict__ slot_map,
        const int32_t  * __restrict__ expert_ids,
        float          * __restrict__ out,
        int row_u32,
        int n_rows,
        int stride_u32,
        int write_through_slot,
        int host_expert_shift) {
    const int k_slot = blockIdx.y; // 0..7
    const int expert = expert_ids[k_slot];
    const int slot   = slot_map[expert];
    const bool is_miss = (slot < 0);
    // Rotate host expert address across launches/iterations to avoid repeated-address L3/TLB caching
    const int host_expert = (expert + host_expert_shift) & 255;
    const uint32_t * base = (!is_miss)
        ? (vram_pool   + (size_t) slot        * stride_u32)
        : (host_mapped + (size_t) host_expert * stride_u32);
    uint32_t * wt_base = (is_miss && write_through_slot >= 0)
        ? (vram_pool + (size_t) write_through_slot * stride_u32)
        : nullptr;

    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n_rows) { return; }

    const uint32_t * rptr = base + (size_t) row * row_u32;
    uint32_t * wptr = wt_base ? (wt_base + (size_t) row * row_u32) : nullptr;
    uint32_t acc = 0;
    // Match MMVQ's int2 (8-byte) stride pattern per lane across the row
    const int n_i2 = row_u32 / 2;
    const uint2 * rptr2 = reinterpret_cast<const uint2 *>(rptr);
    uint2 * wptr2 = reinterpret_cast<uint2 *>(wptr);
    for (int i = threadIdx.x; i < n_i2; i += 32) {
        uint2 v = rptr2[i];
        if (wptr2) { wptr2[i] = v; }
        acc ^= v.x ^ v.y;
    }
    if ((row_u32 & 1) && threadIdx.x == 0) {
        uint32_t tail = rptr[row_u32 - 1];
        if (wptr) { wptr[row_u32 - 1] = tail; }
        acc ^= tail;
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc ^= __shfl_xor_sync(0xffffffff, acc, off);
    }
    if (threadIdx.x == 0) {
        out[k_slot * n_rows + row] = (float) (acc & 0xff);
    }
}

static float time_kernel(
        uint32_t * vram_pool, const uint32_t * host_mapped,
        const int32_t * d_slot_map, const int32_t * d_ids, float * d_out,
        int row_u32, int n_rows, int stride_u32, int iters, cudaStream_t s,
        int write_through_slot = -1) {
    dim3 block(32, 4);
    dim3 grid((n_rows + 3) / 4, 8);
    for (int i = 0; i < 5; ++i) {
        mmvq_read_probe<<<grid, block, 0, s>>>(vram_pool, host_mapped, d_slot_map, d_ids, d_out, row_u32, n_rows, stride_u32, write_through_slot, (i * 13) & 255);
    }
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, s);
    for (int i = 0; i < iters; ++i) {
        mmvq_read_probe<<<grid, block, 0, s>>>(vram_pool, host_mapped, d_slot_map, d_ids, d_out, row_u32, n_rows, stride_u32, write_through_slot, (i * 13) & 255);
    }
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / iters;
}

int main(int argc, char ** argv) {
    int can_map = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (sm_%d%d), canMapHostMemory=%d, unifiedAddressing=%d\n",
                prop.name, prop.major, prop.minor, can_map, prop.unifiedAddressing);
    if (!can_map) {
        std::fprintf(stderr, "Host memory mapping unsupported on device 0\n");
        return 2;
    }

    // 144 MiB covers 256 experts x 557,056 B (~136 MiB)
    constexpr size_t kHostBytes = 144ULL * 1024ULL * 1024ULL;
    void * host_ptr = nullptr;
    bool is_mmap = false;
    int fd = -1;

    if (argc > 1) {
        fd = open(argv[1], O_RDONLY);
        if (fd < 0) { std::perror("open"); return 1; }
        host_ptr = mmap(nullptr, kHostBytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (host_ptr == MAP_FAILED) { std::perror("mmap"); close(fd); return 1; }
        is_mmap = true;
        volatile uint8_t sink = 0;
        const auto * p = static_cast<const uint8_t *>(host_ptr);
        for (size_t off = 0; off < kHostBytes; off += 4096) { sink ^= p[off]; }
        (void) sink;
    } else {
        if (posix_memalign(&host_ptr, 4096, kHostBytes) != 0) { return 1; }
        std::memset(host_ptr, 0x5a, kHostBytes);
    }

    unsigned reg_flags = cudaHostRegisterPortable | cudaHostRegisterMapped |
                         (is_mmap ? cudaHostRegisterReadOnly : 0);
    cudaError_t rerr = cudaHostRegister(host_ptr, kHostBytes, reg_flags);
    std::printf("cudaHostRegister(%s, %.1f MiB, Portable|Mapped%s): %s\n",
                is_mmap ? "mmap" : "anon", kHostBytes / (1024.0 * 1024.0),
                is_mmap ? "|ReadOnly" : "", cudaGetErrorString(rerr));
    if (rerr != cudaSuccess) {
        if (is_mmap) { munmap(host_ptr, kHostBytes); close(fd); } else { free(host_ptr); }
        return 1;
    }

    void * dev_host_ptr = nullptr;
    CHECK_CUDA(cudaHostGetDevicePointer(&dev_host_ptr, host_ptr, 0));
    cudaPointerAttributes attr{};
    CHECK_CUDA(cudaPointerGetAttributes(&attr, dev_host_ptr));
    std::printf("cudaHostGetDevicePointer: host=%p dev=%p same_va=%d mem_type=%d\n",
                host_ptr, dev_host_ptr, int(host_ptr == dev_host_ptr), int(attr.type));

    void * d_vram = nullptr;
    float * d_out = nullptr;
    int32_t * d_slot_map = nullptr;
    int32_t * d_ids = nullptr;
    int32_t * h_ids_pinned = nullptr;
    CHECK_CUDA(cudaMalloc(&d_vram, 64ULL * 1024ULL * 1024ULL));
    CHECK_CUDA(cudaMemset(d_vram, 0x33, 64ULL * 1024ULL * 1024ULL));
    CHECK_CUDA(cudaMalloc(&d_out, 8 * 2048 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_slot_map, 256 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ids, 8 * sizeof(int32_t)));
    CHECK_CUDA(cudaHostAlloc(&h_ids_pinned, 8 * sizeof(int32_t), cudaHostAllocDefault));

    cudaStream_t s;
    CHECK_CUDA(cudaStreamCreate(&s));

    // 1. Baseline cudaMemcpyAsync H2D bandwidth (401 KB and 557 KB scattered slabs)
    for (size_t sz : { (size_t) 401408, (size_t) 557056 }) {
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        for (int i = 0; i < 5; ++i) {
            cudaMemcpyAsync(d_vram, host_ptr, sz * 8, cudaMemcpyHostToDevice, s);
        }
        cudaEventRecord(a, s);
        for (int i = 0; i < 50; ++i) {
            for (int k = 0; k < 8; ++k) {
                size_t expert = ((i * 7 + k * 29) & 255);
                cudaMemcpyAsync((uint8_t *) d_vram + k * sz, (const uint8_t *) host_ptr + expert * sz,
                                sz, cudaMemcpyHostToDevice, s);
            }
        }
        cudaEventRecord(b, s);
        cudaEventSynchronize(b);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        double bytes = 50.0 * 8.0 * sz;
        std::printf("DMA baseline scattered (%zu B x 8): %.3f ms/call, %.2f GB/s\n", sz, ms / 50.0, bytes / (ms * 1e6));
        cudaEventDestroy(a); cudaEventDestroy(b);
    }

    // 2. MMVQ read probe: 0/8, 1/8 (87.5% hit), 2/8 (75% hit), 8/8 misses
    struct Shape { const char * name; int rows; int row_bytes; int stride_bytes; };
    Shape shapes[] = {
        { "IQ3_XXS (512x784B=401KB)", 512,  784, 401408 },
        { "IQ4_XS (2048x272B=557KB)", 2048, 272, 557056 },
    };

    int32_t h_ids[8] = { 3, 29, 67, 101, 139, 173, 211, 241 };
    CHECK_CUDA(cudaMemcpy(d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice));

    for (const auto & sh : shapes) {
        std::printf("\n--- %s ---\n", sh.name);
        for (int n_miss : { 0, 1, 2, 8 }) {
            std::vector<int32_t> h_map(256, -1);
            for (int k = 0; k < 8; ++k) {
                h_map[h_ids[k]] = (k < (8 - n_miss)) ? k : -1;
            }
            CHECK_CUDA(cudaMemcpy(d_slot_map, h_map.data(), 256 * sizeof(int32_t), cudaMemcpyHostToDevice));
            float ms = time_kernel(
                (uint32_t *) d_vram, (const uint32_t *) dev_host_ptr,
                d_slot_map, d_ids, d_out,
                sh.row_bytes / 4, sh.rows, sh.stride_bytes / 4, 50, s, -1);
            double total_bytes = 8.0 * sh.stride_bytes;
            double miss_bytes  = (double) n_miss * sh.stride_bytes;
            double eff_gbs     = total_bytes / (ms * 1e6);
            double miss_gbs    = n_miss ? (miss_bytes / (ms * 1e6)) : 0.0;
            std::printf("  misses=%d/8: %.4f ms/op  (eff %.1f GB/s%s",
                        n_miss, ms, eff_gbs, n_miss ? "" : " VRAM)\n");
            if (n_miss) {
                std::printf(", miss_bw=%.2f GB/s, 120-op token equiv=%.2f ms)\n", miss_gbs, ms * 120.0);
            }
        }
    }

    // 3. Mock 40-layer token: 40x(D2H sync + DMA 1 miss + 3xMMVQ) vs 1 CUDA Graph (zero-copy 1/8 miss, 0 mid-token syncs)
    std::printf("\n--- 40-layer mock token (1/8 miss = 87.5%% hit rate, 120 ops) ---\n");
    std::vector<int32_t> h_map_1miss(256, -1);
    for (int k = 0; k < 7; ++k) { h_map_1miss[h_ids[k]] = k; }
    CHECK_CUDA(cudaMemcpy(d_slot_map, h_map_1miss.data(), 256 * sizeof(int32_t), cudaMemcpyHostToDevice));
    dim3 block(32, 4);
    dim3 g_gu((512 + 3) / 4, 8);
    dim3 g_dn((2048 + 3) / 4, 8);

    // 3a. Current style: 40 per-layer D2H + cudaStreamSynchronize + 3x direct DMA + 3x VRAM MMVQ
    std::vector<int32_t> h_map_allhit(256, -1);
    for (int k = 0; k < 8; ++k) { h_map_allhit[h_ids[k]] = k; }
    int32_t * d_slot_allhit = nullptr;
    CHECK_CUDA(cudaMalloc(&d_slot_allhit, 256 * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_slot_allhit, h_map_allhit.data(), 256 * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaEvent_t ta, tb;
    cudaEventCreate(&ta); cudaEventCreate(&tb);
    cudaEventRecord(ta, s);
    for (int it = 0; it < 20; ++it) {
        for (int l = 0; l < 40; ++l) {
            cudaMemcpyAsync(h_ids_pinned, d_ids, 8 * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            cudaMemcpyAsync((uint8_t *) d_vram + 7 * 401408, (const uint8_t *) host_ptr + ((l * 3 + 0) & 255) * 401408, 401408, cudaMemcpyHostToDevice, s);
            mmvq_read_probe<<<g_gu, block, 0, s>>>((uint32_t *) d_vram, (uint32_t *) dev_host_ptr, d_slot_allhit, d_ids, d_out, 784/4, 512, 401408/4, -1, 0);
            cudaMemcpyAsync((uint8_t *) d_vram + 7 * 401408, (const uint8_t *) host_ptr + ((l * 3 + 1) & 255) * 401408, 401408, cudaMemcpyHostToDevice, s);
            mmvq_read_probe<<<g_gu, block, 0, s>>>((uint32_t *) d_vram, (uint32_t *) dev_host_ptr, d_slot_allhit, d_ids, d_out, 784/4, 512, 401408/4, -1, 0);
            cudaMemcpyAsync((uint8_t *) d_vram + 7 * 557056, (const uint8_t *) host_ptr + ((l * 3 + 2) & 255) * 557056, 557056, cudaMemcpyHostToDevice, s);
            mmvq_read_probe<<<g_dn, block, 0, s>>>((uint32_t *) d_vram, (uint32_t *) dev_host_ptr, d_slot_allhit, d_ids, d_out, 272/4, 2048, 557056/4, -1, 0);
        }
    }
    cudaEventRecord(tb, s);
    cudaEventSynchronize(tb);
    float ms_sync = 0.0f;
    cudaEventElapsedTime(&ms_sync, ta, tb);
    std::printf("  3a. 40-sync + direct DMA + VRAM MMVQ:             %.2f ms/token\n", ms_sync / 20.0f);

    // 3b. A2 style: 1 CUDA Graph with 0 mid-token syncs + zero-copy miss fallback (rotated host experts across all 120 ops)
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int l = 0; l < 40; ++l) {
        mmvq_read_probe<<<g_gu, block, 0, s>>>((uint32_t *) d_vram, (uint32_t *) dev_host_ptr, d_slot_map, d_ids, d_out, 784/4, 512, 401408/4, -1, (l * 3 + 0) & 255);
        mmvq_read_probe<<<g_gu, block, 0, s>>>((uint32_t *) d_vram, (uint32_t *) dev_host_ptr, d_slot_map, d_ids, d_out, 784/4, 512, 401408/4, -1, (l * 3 + 1) & 255);
        mmvq_read_probe<<<g_dn, block, 0, s>>>((uint32_t *) d_vram, (uint32_t *) dev_host_ptr, d_slot_map, d_ids, d_out, 272/4, 2048, 557056/4, -1, (l * 3 + 2) & 255);
    }
    CHECK_CUDA(cudaStreamEndCapture(s, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphLaunch(exec, s));
    CHECK_CUDA(cudaStreamSynchronize(s));

    cudaEventRecord(ta, s);
    for (int it = 0; it < 20; ++it) {
        CHECK_CUDA(cudaGraphLaunch(exec, s));
    }
    cudaEventRecord(tb, s);
    cudaEventSynchronize(tb);
    float ms_graph = 0.0f;
    cudaEventElapsedTime(&ms_graph, ta, tb);
    std::printf("  3b. 1-Graph zero-copy miss (0 syncs, 0%% refill):  %.2f ms/token  (delta %+.2f ms)\n",
                ms_graph / 20.0f, (ms_sync - ms_graph) / 20.0f);

    // 3c. 1-Graph zero-copy miss + end-of-token DMA refill at 25%, 50%, 100% promotion fraction
    // Victim slots 8..103 are strictly disjoint from live hit slots 0..6 (and fit inside 64 MiB d_vram: 104 * 557KB = 57.9 MiB)
    for (int pct : { 25, 50, 100 }) {
        int n_refill = (40 * pct) / 100;
        cudaEventRecord(ta, s);
        for (int it = 0; it < 20; ++it) {
            CHECK_CUDA(cudaGraphLaunch(exec, s));
            for (int l = 0; l < n_refill; ++l) {
                int v0 = 8 + ((l * 3 + 0) % 96);
                int v1 = 8 + ((l * 3 + 1) % 96);
                int v2 = 8 + ((l * 3 + 2) % 96);
                cudaMemcpyAsync((uint8_t *) d_vram + (size_t) v0 * 401408, (const uint8_t *) host_ptr + ((l * 3 + 0) & 255) * 401408, 401408, cudaMemcpyHostToDevice, s);
                cudaMemcpyAsync((uint8_t *) d_vram + (size_t) v1 * 401408, (const uint8_t *) host_ptr + ((l * 3 + 1) & 255) * 401408, 401408, cudaMemcpyHostToDevice, s);
                cudaMemcpyAsync((uint8_t *) d_vram + (size_t) v2 * 557056, (const uint8_t *) host_ptr + ((l * 3 + 2) & 255) * 557056, 557056, cudaMemcpyHostToDevice, s);
            }
        }
        cudaEventRecord(tb, s);
        cudaEventSynchronize(tb);
        float ms_refill = 0.0f;
        cudaEventElapsedTime(&ms_refill, ta, tb);
        std::printf("  3c. 1-Graph + %3d%% end-of-token DMA refill:       %.2f ms/token  (delta %+.2f ms)\n",
                    pct, ms_refill / 20.0f, (ms_sync - ms_refill) / 20.0f);
    }

    // 3d. 1-Graph single-pass write-through (kernel populates disjoint VRAM victim slots 8..103 while reading rotated UVA -> 0 extra PCIe!)
    cudaGraph_t graph_wt = nullptr;
    cudaGraphExec_t exec_wt = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int l = 0; l < 40; ++l) {
        int v0 = 8 + ((l * 3 + 0) % 96);
        int v1 = 8 + ((l * 3 + 1) % 96);
        int v2 = 8 + ((l * 3 + 2) % 96);
        mmvq_read_probe<<<g_gu, block, 0, s>>>((uint32_t *) d_vram, (uint32_t *) dev_host_ptr, d_slot_map, d_ids, d_out, 784/4, 512, 401408/4, v0, (l * 3 + 0) & 255);
        mmvq_read_probe<<<g_gu, block, 0, s>>>((uint32_t *) d_vram, (uint32_t *) dev_host_ptr, d_slot_map, d_ids, d_out, 784/4, 512, 401408/4, v1, (l * 3 + 1) & 255);
        mmvq_read_probe<<<g_dn, block, 0, s>>>((uint32_t *) d_vram, (uint32_t *) dev_host_ptr, d_slot_map, d_ids, d_out, 272/4, 2048, 557056/4, v2, (l * 3 + 2) & 255);
    }
    CHECK_CUDA(cudaStreamEndCapture(s, &graph_wt));
    CHECK_CUDA(cudaGraphInstantiate(&exec_wt, graph_wt, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphLaunch(exec_wt, s));
    CHECK_CUDA(cudaStreamSynchronize(s));

    cudaEventRecord(ta, s);
    for (int it = 0; it < 20; ++it) {
        CHECK_CUDA(cudaGraphLaunch(exec_wt, s));
    }
    cudaEventRecord(tb, s);
    cudaEventSynchronize(tb);
    float ms_wt = 0.0f;
    cudaEventElapsedTime(&ms_wt, ta, tb);
    std::printf("  3d. 1-Graph write-through cache fill (0 extra DMA): %.2f ms/token (delta %+.2f ms)\n",
                ms_wt / 20.0f, (ms_sync - ms_wt) / 20.0f);
    cudaGraphExecDestroy(exec_wt); cudaGraphDestroy(graph_wt);

    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
    cudaEventDestroy(ta); cudaEventDestroy(tb);
    cudaFree(d_slot_allhit); cudaFreeHost(h_ids_pinned);
    cudaStreamDestroy(s);
    cudaFree(d_ids); cudaFree(d_slot_map); cudaFree(d_out); cudaFree(d_vram);
    cudaHostUnregister(host_ptr);
    if (is_mmap) { munmap(host_ptr, kHostBytes); close(fd); } else { free(host_ptr); }
    return 0;
}
