// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Michael Wand
// Standalone Blackwell (RTX 50-series / GB20x) PCIe + Tensor Core Xid 79 Reproducer
//
// Zero external dependencies (standard CUDA Runtime only). Exercises the two
// hardware stress envelopes observed to trigger Blackwell Xid 79 ("GPU has
// fallen off the bus") on unhardened PCIe Gen5 links:
//   1. --mode dma-compute (default): sustained high-bandwidth bidirectional
//      pinned Host<->Device PCIe DMA concurrent with SM80+/SM120 INT8 Tensor
//      Core MMA streaming, interrupted by periodic 2-second quiet pauses to
//      provoke PCIe/PM state transitions.
//   2. --mode pulse: pure device compute-pulse (streaming changing tiles from
//      VRAM through INT8 Tensor Cores at configurable 20 ms duty cycles with
//      periodic 2-second quiet pauses).
//   3. --mode pcie: bidirectional pinned Host<->Device DMA with byte checks.
//
// Every compute batch and DMA transfer verifies exact deterministic output so
// silent arithmetic or DMA corruption is reported separately from bus loss.
//
// Build:
//   nvcc -O3 -arch=sm_120 -Xcompiler -Wall,-Wextra -o blackwell_xid79_repro blackwell_xid79_repro.cu
//   (For RTX 40/30-series comparison, use -arch=sm_89 or -arch=sm_80.)
//
// Example runs:
//   ./blackwell_xid79_repro --mode dma-compute --seconds 600 --pause-every 52
//   ./blackwell_xid79_repro --mode pulse --seconds 300 --period-ms 20 --duty 60 --pause-every 52

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <chrono>
#include <string>
#include <thread>

static long long mono_us() {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

static void sleep_us(long long usec) {
    if (usec <= 0) return;
    std::this_thread::sleep_for(std::chrono::microseconds(usec));
}

static void cuda_check(cudaError_t rc, const char* expr, int line) {
    if (rc == cudaSuccess) return;
    fprintf(stderr,
            "{\"mono_us\":%lld,\"event\":\"cuda_error\",\"code\":%d,\"name\":\"%s\",\"expr\":\"%s\",\"line\":%d}\n",
            mono_us(), (int)rc, cudaGetErrorName(rc), expr, line);
    fflush(stderr);
    // Exit immediately so CUDA teardown cannot mask the first observed error.
    _Exit(10);
}
#define CUDA_OK(expr) cuda_check((expr), #expr, __LINE__)

// Standard PTX SM80+ / Blackwell SM120 signed INT8 m16n8k32 Tensor Core MMA.
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t d[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__host__ __device__ static __forceinline__ uint32_t dma_pattern(uint32_t idx, uint32_t salt) {
    uint32_t v = (idx ^ salt) * 0x9e3779b9u + 0x1234567u;
    return v ^ (v >> 13);
}

__global__ void verify_dma_kernel(const uint32_t* __restrict__ buf, uint32_t n_words,
                                  uint32_t salt, unsigned* __restrict__ err_flags) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_words && buf[i] != dma_pattern(i, salt)) {
        atomicOr(err_flags, 1u);
    }
}

// Streaming VRAM -> INT8 Tensor Core kernel with exact per-warp reference check.
// Exercises VRAM bandwidth, operand switching, and Tensor Core power delivery
// simultaneously without requiring any external dataset or model weights.
__global__ void stream_mma_kernel(const uint4* __restrict__ src, uint32_t mask_vec4,
                                  unsigned* __restrict__ err_flags, uint32_t seed,
                                  int tiles, int reuse) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = blockDim.x * gridDim.x;
    int32_t d[2][4][4] = {};
    int32_t ref[2] = {};

    #pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
        uint32_t base = tid + (uint32_t)tile * (4u * stride) + seed * 131072u;
        uint4 x = src[base & mask_vec4];
        uint4 y = src[(base + stride) & mask_vec4];
        uint4 p = src[(base + 2u * stride) & mask_vec4];
        uint4 q = src[(base + 3u * stride) & mask_vec4];
        const uint32_t a[2][4] = {{x.x, x.y, x.z, x.w}, {y.x, y.y, y.z, y.w}};
        const uint32_t b[4][2] = {{p.x, p.y}, {p.z, p.w}, {q.x, q.y}, {q.z, q.w}};

        #pragma unroll 1
        for (int k = 0; k < reuse; ++k) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_s8_m16n8k32(d[i][j], a[i], b[(j + k) & 3]);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                ref[i] = __dp4a((int)a[i][0], (int)b[j][0], ref[i]);
                ref[i] = __dp4a((int)a[i][2], (int)b[j][1], ref[i]);
            }
        }
    }

    bool bad = false;
    const int scale = reuse / 4;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int sum = ref[i];
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            bad |= (d[i][j][0] != sum * scale);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (d[i][j][k] != d[i][0][k]) atomicOr(err_flags, 2u);
            }
        }
    }
    if ((tid & 31u) == 0u && bad) atomicOr(err_flags, 4u);
}

static void usage(const char* prog) {
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  --gpu N            CUDA device index (default: 0)\n"
            "  --pci BDF          Select CUDA device by PCI Bus ID (e.g. 0000:02:00.0)\n"
            "  --mode M           dma-compute (default) | pulse | pcie\n"
            "  --seconds S        Total run time in seconds (default: 600)\n"
            "  --period-ms P      Duty-cycle period in ms (default: 20)\n"
            "  --duty D           On-time percentage 1..100 (default: 100 for dma-compute/pcie, 60 for pulse)\n"
            "  --pause-every S    Insert quiet gap every S seconds, 0=off (default: 52)\n"
            "  --pause-ms MS      Quiet gap duration in ms (default: 2000)\n"
            "  --dma-mib M        Pinned DMA buffer MiB per direction, power of 2 >=16 (default: 256)\n"
            "  --grid-mult G      Thread blocks per SM for compute kernel (default: 2 for dma-compute, 1 for pulse)\n",
            prog);
}

int main(int argc, char** argv) {
    std::string mode = "dma-compute";
    std::string pci_bdf;
    int gpu_idx = 0;
    int seconds = 600;
    int period_ms = 20;
    int duty = -1;
    int pause_every_s = 52;
    int pause_ms = 2000;
    int dma_mib = 256;
    int grid_mult = -1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", flag); exit(2); }
            return argv[++i];
        };
        if (a == "--gpu") gpu_idx = atoi(need("--gpu"));
        else if (a == "--pci") pci_bdf = need("--pci");
        else if (a == "--mode") mode = need("--mode");
        else if (a == "--seconds") seconds = atoi(need("--seconds"));
        else if (a == "--period-ms") period_ms = atoi(need("--period-ms"));
        else if (a == "--duty") duty = atoi(need("--duty"));
        else if (a == "--pause-every") pause_every_s = atoi(need("--pause-every"));
        else if (a == "--pause-ms") pause_ms = atoi(need("--pause-ms"));
        else if (a == "--dma-mib") dma_mib = atoi(need("--dma-mib"));
        else if (a == "--grid-mult") grid_mult = atoi(need("--grid-mult"));
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else { fprintf(stderr, "Unknown option: %s\n", argv[i]); usage(argv[0]); return 2; }
    }

    if (mode != "dma-compute" && mode != "pulse" && mode != "pcie") {
        fprintf(stderr, "Invalid --mode '%s'\n", mode.c_str());
        return 2;
    }
    if (duty < 0) duty = (mode == "pulse") ? 60 : 100;
    if (grid_mult < 0) grid_mult = (mode == "pulse") ? 1 : 2;
    if (seconds < 1 || period_ms < 5 || duty < 1 || duty > 100 ||
        dma_mib < 16 || (dma_mib & (dma_mib - 1)) != 0 || grid_mult < 1) {
        fprintf(stderr, "Invalid numeric argument (check --dma-mib is power of 2 >= 16).\n");
        return 2;
    }

    if (!pci_bdf.empty()) {
        CUDA_OK(cudaDeviceGetByPCIBusId(&gpu_idx, pci_bdf.c_str()));
    }
    CUDA_OK(cudaSetDevice(gpu_idx));
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, gpu_idx));
    if (prop.major < 8) {
        fprintf(stderr, "Requires SM 8.0+ GPU for m16n8k32 INT8 MMA (found SM %d.%d).\n",
                prop.major, prop.minor);
        return 3;
    }

    char bus_id[32] = {};
    CUDA_OK(cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), gpu_idx));
    printf("{\"mono_us\":%lld,\"event\":\"start\",\"gpu\":\"%s\",\"pci\":\"%s\",\"sm\":\"%d.%d\",\"sms\":%d,\"mode\":\"%s\",\"seconds\":%d,\"duty\":%d,\"period_ms\":%d,\"pause_every_s\":%d,\"dma_mib\":%d}\n",
           mono_us(), prop.name, bus_id, prop.major, prop.minor, prop.multiProcessorCount,
           mode.c_str(), seconds, duty, period_ms, pause_every_s, dma_mib);
    fflush(stdout);

    const bool do_dma = (mode == "dma-compute" || mode == "pcie");
    const bool do_mma = (mode == "dma-compute" || mode == "pulse");
    const size_t bytes = (size_t)dma_mib << 20;
    const uint32_t n_words = (uint32_t)(bytes / sizeof(uint32_t));
    const uint32_t mask_vec4 = (uint32_t)(bytes / sizeof(uint4)) - 1u;
    const uint32_t salt = 0x5a3c96e1u;

    cudaStream_t st_comp{}, st_h2d{}, st_d2h{};
    CUDA_OK(cudaStreamCreateWithFlags(&st_comp, cudaStreamNonBlocking));
    CUDA_OK(cudaStreamCreateWithFlags(&st_h2d, cudaStreamNonBlocking));
    CUDA_OK(cudaStreamCreateWithFlags(&st_d2h, cudaStreamNonBlocking));

    unsigned* d_err = nullptr;
    uint32_t *h_in = nullptr, *h_out = nullptr, *d_tx = nullptr, *d_rx = nullptr;
    CUDA_OK(cudaMalloc(&d_err, sizeof(unsigned)));
    CUDA_OK(cudaMemsetAsync(d_err, 0, sizeof(unsigned), st_comp));
    CUDA_OK(cudaMallocHost(&h_in, bytes));
    CUDA_OK(cudaMallocHost(&h_out, bytes));
    CUDA_OK(cudaMalloc(&d_tx, bytes));
    CUDA_OK(cudaMalloc(&d_rx, bytes));

    for (uint32_t i = 0; i < n_words; ++i) h_in[i] = dma_pattern(i, salt);
    CUDA_OK(cudaMemcpyAsync(d_tx, h_in, bytes, cudaMemcpyHostToDevice, st_comp));
    CUDA_OK(cudaMemcpyAsync(d_rx, h_in, bytes, cudaMemcpyHostToDevice, st_comp));
    CUDA_OK(cudaStreamSynchronize(st_comp));

    const int blocks = prop.multiProcessorCount * grid_mult;
    const long long t_start = mono_us();
    const long long t_end = t_start + (long long)seconds * 1000000LL;
    long long t_next_report = t_start + 5000000LL;
    long long t_next_pause = (pause_every_s > 0) ? (t_start + (long long)pause_every_s * 1000000LL) : (t_end + 1);
    long long batches = 0;
    long long window_batches = 0;
    long long t_window_start = t_start;

    while (mono_us() < t_end) {
        if (pause_every_s > 0 && mono_us() >= t_next_pause) {
            printf("{\"mono_us\":%lld,\"event\":\"pause\",\"batches\":%lld,\"ms\":%d}\n",
                   mono_us(), batches, pause_ms);
            fflush(stdout);
            long long gap = std::min((long long)pause_ms * 1000LL, t_end - mono_us());
            sleep_us(gap);
            t_next_pause = mono_us() + (long long)pause_every_s * 1000000LL;
            t_window_start = mono_us();
            window_batches = 0;
            continue;
        }

        const long long t_period_end = std::min(t_end, mono_us() + (long long)period_ms * 1000LL);
        const long long t_active_end = std::min(t_end, mono_us() + (long long)period_ms * 10LL * duty);

        do {
            ++batches;
            ++window_batches;

            if (do_dma) {
                CUDA_OK(cudaMemcpyAsync(d_rx, h_in, bytes, cudaMemcpyHostToDevice, st_h2d));
                CUDA_OK(cudaMemcpyAsync(h_out, d_tx, bytes, cudaMemcpyDeviceToHost, st_d2h));
            }
            if (do_mma) {
                const int launches = (mode == "pulse") ? 6 : 4;
                for (int k = 0; k < launches; ++k) {
                    stream_mma_kernel<<<blocks, 128, 0, st_comp>>>(
                        reinterpret_cast<const uint4*>(d_tx), mask_vec4, d_err,
                        (uint32_t)(batches * 8 + k), 64, 16);
                    CUDA_OK(cudaGetLastError());
                }
            }
            if (do_dma) {
                CUDA_OK(cudaStreamSynchronize(st_h2d));
                CUDA_OK(cudaStreamSynchronize(st_d2h));
                // Spot-check returned host buffer + full device verify every 8 batches.
                uint32_t probe = (uint32_t)((batches * 15485863ULL) % n_words);
                if (h_out[probe] != dma_pattern(probe, salt)) {
                    fprintf(stderr, "{\"mono_us\":%lld,\"event\":\"dma_mismatch\",\"batch\":%lld}\n",
                            mono_us(), batches);
                    _Exit(11);
                }
                if ((batches & 7LL) == 0) {
                    verify_dma_kernel<<<n_words / 256u, 256u, 0, st_comp>>>(d_rx, n_words, salt, d_err);
                    CUDA_OK(cudaGetLastError());
                }
            }

            CUDA_OK(cudaStreamSynchronize(st_comp));
            unsigned err_flag = 0;
            CUDA_OK(cudaMemcpy(&err_flag, d_err, sizeof(err_flag), cudaMemcpyDeviceToHost));
            if (err_flag != 0u) {
                fprintf(stderr, "{\"mono_us\":%lld,\"event\":\"device_integrity_error\",\"flags\":%u,\"batch\":%lld}\n",
                        mono_us(), err_flag, batches);
                _Exit(12);
            }

            long long now = mono_us();
            if (now >= t_next_report) {
                double win_s = std::max(1e-6, (double)(now - t_window_start) / 1e6);
                double gbs_each = do_dma ? ((double)window_batches * (double)bytes / 1e9 / win_s) : 0.0;
                printf("{\"mono_us\":%lld,\"event\":\"progress\",\"elapsed_s\":%.1f,\"batches\":%lld,\"h2d_gbs\":%.2f,\"d2h_gbs\":%.2f,\"errors\":0}\n",
                       now, (double)(now - t_start) / 1e6, batches, gbs_each, gbs_each);
                fflush(stdout);
                t_next_report = now + 5000000LL;
                t_window_start = now;
                window_batches = 0;
            }
        } while (mono_us() < t_active_end);

        if (duty < 100) {
            sleep_us(t_period_end - mono_us());
        }
    }

    if (do_dma && memcmp(h_in, h_out, bytes) != 0) {
        fprintf(stderr, "{\"mono_us\":%lld,\"event\":\"final_dma_mismatch\"}\n", mono_us());
        _Exit(11);
    }

    CUDA_OK(cudaStreamDestroy(st_comp));
    CUDA_OK(cudaStreamDestroy(st_h2d));
    CUDA_OK(cudaStreamDestroy(st_d2h));
    CUDA_OK(cudaFree(d_tx));
    CUDA_OK(cudaFree(d_rx));
    CUDA_OK(cudaFree(d_err));
    CUDA_OK(cudaFreeHost(h_in));
    CUDA_OK(cudaFreeHost(h_out));

    printf("{\"mono_us\":%lld,\"event\":\"complete\",\"elapsed_s\":%.2f,\"batches\":%lld,\"errors\":0}\n",
           mono_us(), (double)(mono_us() - t_start) / 1e6, batches);
    fflush(stdout);
    return 0;
}
