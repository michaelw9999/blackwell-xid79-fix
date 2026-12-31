// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Michael Wand
// Standalone Blackwell (RTX 50-series / GB20x) PCIe + Tensor Core Xid 79
// Reproducer with built-in Linux no-reboot ACPI slot reset & BAR1 restoration.
//
// Zero external dependencies (standard C++17 + CUDA Runtime only).
// Exercises the hardware stress envelopes observed to trigger Blackwell Xid 79
// ("GPU has fallen off the bus") on stock PCIe Gen5 links:
//   1. --mode dma-compute (default): sustained bidirectional pinned Host<->Device
//      PCIe DMA concurrent with SM80+/SM120 INT8 Tensor Core MMA streaming,
//      interrupted by periodic 2-second quiet pauses to provoke PCIe/PM state
//      transitions.
//   2. --mode pulse: pure device compute-pulse (streaming changing tiles from
//      VRAM through INT8 Tensor Cores at 20 ms duty cycles + 2 s pauses).
//   3. --mode pcie: bidirectional pinned Host<->Device DMA with byte checks.
//   4. --verify: single-batch CUDA compute + integrity check.
//
// Built-in Linux no-reboot GPU recovery (--auto-recover / --recover-now):
//   When run with --auto-recover (as root / via sudo), the parent process never
//   opens /dev/nvidia* and forks the CUDA workload in a child process (dropping
//   to SUDO_UID/SUDO_GID when available). If Xid 79 occurs, the child exits
//   immediately so all /dev/nvidia* handles close, and the parent automatically
//   executes a safe ACPI slot power cycle (clearing Blackwell's latched WPR2),
//   restores full Resizable BAR1 (e.g. 32 GiB), reloads the driver stack, and
//   verifies CUDA compute in a fresh child — all without rebooting the host.
//
// Build:
//   make
//   (or: nvcc -O3 -std=c++17 -cudart static -gencode arch=compute_120,code=sm_120
//        -gencode arch=compute_120,code=compute_120 -o blackwell_xid79_repro blackwell_xid79_repro.cu)

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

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
    // Exit immediately so CUDA teardown cannot mask the first error or wedge /dev/nvidia*.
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

struct Options {
    std::string mode = "dma-compute";
    std::string pci_bdf;
    std::string bridge_bdf;
    std::string acpi_pxp;
    int gpu_idx = 0;
    int seconds = 600;
    int period_ms = 20;
    int duty = -1;
    int pause_every_s = 52;
    int pause_ms = 2000;
    int dma_mib = 256;
    int grid_mult = -1;
    int hold_s = 20;
    bool verify_only = false;
    bool auto_recover = false;
    bool recover_now = false;
    bool dry_run_recover = false;
};

#ifndef _WIN32
// Embedded Linux no-reboot ACPI slot reset + 32 GiB BAR1 restoration routine.
// Executed ONLY by the parent supervisor after the CUDA child has exited.
static const char* kEmbeddedAcpiReset = R"SH(
set -u
set -o pipefail

GPU="$1"
BRIDGE="$2"
ACPI_PXP="$3"
OFF_HOLD_S="$4"
DRY="$5"

log() { printf '[recover %(%H:%M:%S)T] %s\n' -1 "$*"; }
die() { printf '[recover %(%H:%M:%S)T] FATAL: %s\n' -1 "$*" >&2; exit 1; }

[ "$(id -u)" = 0 ] || die "built-in recovery requires root (run with sudo)"

if [ -z "$GPU" ]; then
    gpus=()
    for d in /sys/bus/pci/devices/*; do
        [ -f "$d/vendor" ] && [ "$(cat "$d/vendor")" = "0x10de" ] || continue
        cls=$(cat "$d/class" 2>/dev/null || true)
        case "$cls" in 0x030000|0x030200) gpus+=("$(basename "$d")") ;; esac
    done
    if [ "${#gpus[@]}" -eq 1 ]; then
        GPU="${gpus[0]}"
    else
        die "found ${#gpus[@]} NVIDIA GPUs (${gpus[*]}); pass --pci 0000:xx:00.0"
    fi
fi

if [ -z "$BRIDGE" ]; then
    if [ -e "/sys/bus/pci/devices/$GPU" ]; then
        BRIDGE=$(basename "$(dirname "$(readlink -f "/sys/bus/pci/devices/$GPU")")")
    else
        die "GPU $GPU absent from sysfs; pass --bridge 0000:00:xx.x"
    fi
fi

GPU_BUS="${GPU%:*.*}"
GPU_SHORT="${GPU#0000:}"
BRIDGE_SHORT="${BRIDGE#0000:}"
AUD="${GPU%.*}.1"
AUD_SHORT="${AUD#0000:}"

if [ -z "$ACPI_PXP" ] && [ -f "/sys/bus/pci/devices/$BRIDGE/firmware_node/path" ]; then
    rp_acpi=$(cat "/sys/bus/pci/devices/$BRIDGE/firmware_node/path" 2>/dev/null || true)
    [ -n "$rp_acpi" ] && ACPI_PXP="${rp_acpi}.PXP"
fi

log "target GPU=$GPU Bridge=$BRIDGE ACPI_PXP=${ACPI_PXP:-<none>}"

behind=$(ls /sys/bus/pci/devices/ 2>/dev/null | grep "^${GPU_BUS}:" | tr '\n' ' ')
case "$behind" in
    "$GPU $AUD "|"$GPU "|"") : ;;
    *) die "unexpected devices behind bus $GPU_BUS: '$behind'" ;;
esac

for mp in / /boot /home /var /tmp; do
    src=$(findmnt -n -o SOURCE --target "$mp" 2>/dev/null | head -1)
    case "$src" in /dev/nvme*)
        blk=$(basename "$src" | sed 's/p[0-9]*$//')
        case "$(readlink -f "/sys/block/$blk/device" 2>/dev/null)" in
            *"${GPU_BUS}:"*|*"${BRIDGE}"*) die "$mp ($src) sits behind $BRIDGE" ;;
        esac ;;
    esac
done
for n in /sys/class/net/*; do
    [ -e "$n/device" ] || continue
    case "$(readlink -f "$n/device")" in
        *"${GPU_BUS}:"*|*"${BRIDGE}"*) die "network interface $(basename "$n") sits behind $BRIDGE" ;;
    esac
done
log "safety checks passed (isolated GPU bus, no FS/NIC behind bridge)"

if [ "$DRY" = 1 ]; then
    modprobe acpi_call 2>/dev/null || true
    if [ -e /proc/acpi/call ] && [ -n "$ACPI_PXP" ]; then
        printf '%s\n' "${ACPI_PXP}._STA" > /proc/acpi/call 2>/dev/null || true
        sta=$(tr -d '\0' < /proc/acpi/call 2>/dev/null || true)
        log "DRY: ${ACPI_PXP}._STA -> ${sta:-<no answer>}"
    else
        log "DRY: acpi_call or ACPI_PXP not ready (install acpi_call or pass --acpi-pxp)"
    fi
    log "DRY: complete (no changes made)"
    exit 0
fi

RESTART_UNITS=""
for unit in nvidia-persistenced.service; do
    if systemctl is-active --quiet "$unit" 2>/dev/null; then
        log "stopping $unit (restarted after recovery)"
        systemctl stop "$unit"
        RESTART_UNITS="$RESTART_UNITS $unit"
    fi
done
sleep 1

holders=$(fuser /dev/nvidia* 2>/dev/null | tr -s ' ')
[ -z "$holders" ] || { ps -o pid,user,comm -p $holders 2>/dev/null; die "open /dev/nvidia* clients remain"; }

for m in nvidia_drm nvidia_modeset nvidia_uvm nvidia; do
    [ -d "/sys/module/$m" ] || continue
    timeout 45 modprobe -r "$m" || die "modprobe -r $m timed out; host reboot required"
    log "unloaded $m"
done

acpi_call() {
    printf '%s\n' "$1" > /proc/acpi/call 2>/dev/null || return 1
    tr -d '\0' < /proc/acpi/call
}

modprobe acpi_call 2>/dev/null || true
if [ -e /proc/acpi/call ] && [ -n "$ACPI_PXP" ]; then
    # Detach live endpoints BEFORE removing the root bridge.
    # If the GPU still responds on the bus (e.g. half-wedged at 10de with Mem+/BME+ or
    # after a cold-POR self-reset), removing the bridge directly underneath live children
    # can hang the PCIe root complex or wedge snd_hda_intel teardown.
    gpu_vid_pre=$(setpci -s "$GPU_SHORT" 00.w 2>/dev/null || echo ffff)
    gpu_cmd_pre=$(setpci -s "$GPU_SHORT" COMMAND 2>/dev/null || echo 0000)
    aud_vid_pre=$(setpci -s "$AUD_SHORT" 00.w 2>/dev/null || echo ffff)
    aud_cmd_pre=$(setpci -s "$AUD_SHORT" COMMAND 2>/dev/null || echo 0000)
    if [ "$gpu_vid_pre" = "10de" ] || [ "$aud_vid_pre" = "10de" ]; then
        log "endpoint still responds on bus (gpu=$gpu_vid_pre cmd=0x$gpu_cmd_pre aud=$aud_vid_pre aud_cmd=0x$aud_cmd_pre); detaching children before bridge remove"
        if [ -L "/sys/bus/pci/devices/$AUD/driver" ]; then
            aud_drv=$(basename "$(readlink -f "/sys/bus/pci/devices/$AUD/driver")")
            if [ "$aud_drv" = "snd_hda_intel" ] && [ $(( 0x${aud_cmd_pre:-0} & 2 )) -eq 0 ]; then
                log "WARNING: $AUD has Mem- (0x$aud_cmd_pre) with snd_hda_intel bound; skipping unsafe unbind"
            else
                log "unbinding $AUD from $aud_drv"
                timeout 10 sh -c "printf '%s' '$AUD' > '/sys/bus/pci/devices/$AUD/driver/unbind'" 2>/dev/null || \
                    log "WARNING: unbind of $AUD ($aud_drv) timed out; continuing"
            fi
        fi
        [ "$gpu_vid_pre" = "10de" ] && setpci -s "$GPU_SHORT" COMMAND=0000:0007 2>/dev/null || true
        if [ "$aud_vid_pre" = "10de" ] && [ ! -L "/sys/bus/pci/devices/$AUD/driver" ]; then
            setpci -s "$AUD_SHORT" COMMAND=0000:0007 2>/dev/null || true
        fi
        for dev in "$AUD" "$GPU"; do
            if [ "$dev" = "$AUD" ] && [ -L "/sys/bus/pci/devices/$AUD/driver" ]; then
                continue
            fi
            if [ -e "/sys/bus/pci/devices/$dev/remove" ]; then
                log "removing child endpoint $dev"
                timeout 10 sh -c "echo 1 > '/sys/bus/pci/devices/$dev/remove'" 2>/dev/null || \
                    log "WARNING: remove of $dev timed out; continuing"
            fi
        done
        sleep 1
        # Only assert pre-PXP SBR if the GPU still had Mem/BME enabled (half-wedged live link).
        # If the GPU already self-reset (Mem-/BME- == 0), skip pre-PXP SBR so PXP._OFF power-cycles cleanly.
        if [ $(( 0x${gpu_cmd_pre:-0} & 6 )) -ne 0 ]; then
            log "GPU still had Mem/BME active (0x$gpu_cmd_pre); asserting Secondary Bus Reset on $BRIDGE_SHORT"
            setpci -s "$BRIDGE_SHORT" BRIDGE_CONTROL=40:40 2>/dev/null || true
            sleep 0.1
            setpci -s "$BRIDGE_SHORT" BRIDGE_CONTROL=00:40 2>/dev/null || true
            sleep 0.5
        fi
    fi

    [ -e "/sys/bus/pci/devices/$BRIDGE" ] && { echo 1 > "/sys/bus/pci/devices/$BRIDGE/remove"; sleep 3; }
    log "calling ${ACPI_PXP}._OFF (holding ${OFF_HOLD_S}s to clear WPR2)"
    acpi_call "${ACPI_PXP}._OFF" >/dev/null
    sleep "$OFF_HOLD_S"
    log "calling ${ACPI_PXP}._ON"
    acpi_call "${ACPI_PXP}._ON" >/dev/null
    sleep 4
    echo 1 > /sys/bus/pci/rescan
    sleep 8

    # If the GPU failed to re-enumerate OR came up as un-strapped GB202 (10de:2b80),
    # perform one clean second PXP._OFF -> PXP._ON power cycle instead of an in-band SBR.
    post_did=$(setpci -s "$GPU_SHORT" 02.w 2>/dev/null || echo ffff)
    if [ ! -e "/sys/bus/pci/devices/$GPU" ] || [ "$post_did" = "2b80" ]; then
        log "GPU absent or un-strapped (did=$post_did); running clean second ${ACPI_PXP}._OFF/._ON cycle"
        for dev in "$AUD" "$GPU"; do
            [ -e "/sys/bus/pci/devices/$dev/remove" ] && { echo 1 > "/sys/bus/pci/devices/$dev/remove" 2>/dev/null || true; }
        done
        sleep 1
        [ -e "/sys/bus/pci/devices/$BRIDGE" ] && { echo 1 > "/sys/bus/pci/devices/$BRIDGE/remove" 2>/dev/null || true; sleep 3; }
        acpi_call "${ACPI_PXP}._OFF" >/dev/null
        sleep "$OFF_HOLD_S"
        acpi_call "${ACPI_PXP}._ON" >/dev/null
        sleep 4
        echo 1 > /sys/bus/pci/rescan
        sleep 8
    fi
else
    log "acpi_call or ACPI_PXP unavailable; attempting Secondary Bus Reset fallback"
    [ -e "/sys/bus/pci/devices/$BRIDGE" ] || { echo 1 > /sys/bus/pci/rescan; sleep 3; }
    setpci -s "$BRIDGE_SHORT" BRIDGE_CONTROL=40:40 2>/dev/null || true
    sleep 0.1
    setpci -s "$BRIDGE_SHORT" BRIDGE_CONTROL=00:40 2>/dev/null || true
    sleep 3
    echo 1 > /sys/bus/pci/rescan
    sleep 6
fi

[ -e "/sys/bus/pci/devices/$GPU" ] || die "GPU did not re-enumerate; cold power cycle required"

MAXSPEED=$(cat "/sys/bus/pci/devices/$BRIDGE/max_link_speed" 2>/dev/null || echo "")
for i in $(seq 1 30); do
    vid=$(setpci -s "$GPU_SHORT" 00.w 2>/dev/null || true)
    did=$(setpci -s "$GPU_SHORT" 02.w 2>/dev/null || true)
    sp=$(cat "/sys/bus/pci/devices/$GPU/current_link_speed" 2>/dev/null || true)
    if [ "$vid" = "10de" ] && [ "$did" != "2b80" ] && { [ -z "$MAXSPEED" ] || [ "$sp" = "$MAXSPEED" ]; }; then
        sleep 2
        sp2=$(cat "/sys/bus/pci/devices/$GPU/current_link_speed" 2>/dev/null || true)
        if [ -z "$MAXSPEED" ] || [ "$sp2" = "$MAXSPEED" ]; then
            log "POSTed after ~$((i * 2))s ($sp2, ${vid}:${did})"
            break
        fi
    fi
    sleep 2
done

# Restore full Resizable BAR1 (unload auto-bound idle nvidia first so kernel accepts resize)
rsz="/sys/bus/pci/devices/$GPU/resource1_resize"
if [ -w "$rsz" ]; then
    if [ -L "/sys/bus/pci/devices/$GPU/driver" ] &&
       [ "$(readlink -f "/sys/bus/pci/devices/$GPU/driver")" = /sys/bus/pci/drivers/nvidia ]; then
        holders=$(fuser /dev/nvidia* 2>/dev/null | tr -s ' ')
        if [ -z "$holders" ]; then
            for m in nvidia_drm nvidia_modeset nvidia_uvm nvidia; do
                [ -d "/sys/module/$m" ] || continue
                timeout 45 modprobe -r "$m" || true
            done
        fi
    fi
    want=$(( $(printf '%d' "0x$(cat "$rsz" 2>/dev/null)") ))
    top=-1; n=0; v=$want
    while [ "$v" -gt 0 ]; do
        [ $(( v & 1 )) -eq 1 ] && top=$n
        v=$(( v >> 1 )); n=$(( n + 1 ))
    done
    if [ "$top" -ge 0 ] && echo "$top" > "$rsz" 2>/dev/null; then
        log "BAR1 resized to 2^${top} MiB"
        echo 1 > /sys/bus/pci/rescan
        sleep 3
    fi
fi

modprobe nvidia && modprobe nvidia_uvm
modprobe nvidia_modeset 2>/dev/null || true
modprobe nvidia_drm     2>/dev/null || true
sleep 3
timeout 30 modprobe -r nvidia_uvm 2>/dev/null || true
modprobe nvidia_uvm
sleep 2

timeout 60 nvidia-smi -L || die "GPU did not enumerate after reload; cold power cycle required"
for unit in $RESTART_UNITS; do
    systemctl reset-failed "$unit" 2>/dev/null || true
    systemctl start "$unit" || true
done
log "GPU restored without reboot; BAR1=$(sed -n '2p' "/sys/bus/pci/devices/$GPU/resource" 2>/dev/null || true)"
)SH";

static bool check_recent_xid79() {
    int rc = system("dmesg 2>/dev/null | tail -n 80 | grep -q '79, GPU has fallen off the bus'");
    return rc == 0;
}

static int run_embedded_recovery(const Options& opt, bool dry_run) {
    int pipefd[2];
    if (pipe(pipefd) != 0) return 1;
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]); close(pipefd[1]);
        return 1;
    }
    if (pid == 0) {
        dup2(pipefd[0], STDIN_FILENO);
        close(pipefd[0]); close(pipefd[1]);
        std::string hold_str = std::to_string(opt.hold_s);
        std::string dry_str = dry_run ? "1" : "0";
        execl("/usr/bin/env", "env", "bash", "-s", "--",
              opt.pci_bdf.c_str(), opt.bridge_bdf.c_str(), opt.acpi_pxp.c_str(),
              hold_str.c_str(), dry_str.c_str(), (char*)nullptr);
        _Exit(127);
    }
    close(pipefd[0]);
    const size_t len = strlen(kEmbeddedAcpiReset);
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(pipefd[1], kEmbeddedAcpiReset + off, len - off);
        if (w <= 0) break;
        off += (size_t)w;
    }
    close(pipefd[1]);
    int status = 0;
    waitpid(pid, &status, 0);
    return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : 1;
}

static void drop_sudo_privs_if_possible() {
    if (geteuid() != 0) return;
    const char* uid_s = getenv("SUDO_UID");
    const char* gid_s = getenv("SUDO_GID");
    if (!uid_s || !gid_s) return;
    uid_t uid = (uid_t)strtoul(uid_s, nullptr, 10);
    gid_t gid = (gid_t)strtoul(gid_s, nullptr, 10);
    if (uid != 0 && gid != 0) {
        if (setgid(gid) == 0 && setuid(uid) == 0) return;
    }
}
#endif

static int run_cuda_worker(const Options& opt, bool tiny_verify) {
    int gpu_idx = opt.gpu_idx;
    if (!opt.pci_bdf.empty()) {
        CUDA_OK(cudaDeviceGetByPCIBusId(&gpu_idx, opt.pci_bdf.c_str()));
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
    if (tiny_verify) {
        cudaStream_t st{};
        unsigned* d_err = nullptr;
        uint4* d_buf = nullptr;
        const size_t bytes = 16u << 20;
        const uint32_t mask_vec4 = (uint32_t)(bytes / sizeof(uint4)) - 1u;
        CUDA_OK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        CUDA_OK(cudaMalloc(&d_err, sizeof(unsigned)));
        CUDA_OK(cudaMalloc(&d_buf, bytes));
        CUDA_OK(cudaMemsetAsync(d_err, 0, sizeof(unsigned), st));
        CUDA_OK(cudaMemsetAsync(d_buf, 0x5a, bytes, st));
        stream_mma_kernel<<<prop.multiProcessorCount, 128, 0, st>>>(d_buf, mask_vec4, d_err, 1u, 8, 8);
        CUDA_OK(cudaGetLastError());
        CUDA_OK(cudaStreamSynchronize(st));
        unsigned err_flag = 0;
        CUDA_OK(cudaMemcpy(&err_flag, d_err, sizeof(err_flag), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaFree(d_buf));
        CUDA_OK(cudaFree(d_err));
        CUDA_OK(cudaStreamDestroy(st));
        if (err_flag != 0u) {
            fprintf(stderr, "{\"mono_us\":%lld,\"event\":\"verify_failed\",\"flags\":%u}\n", mono_us(), err_flag);
            _Exit(12);
        }
        printf("{\"mono_us\":%lld,\"event\":\"verified\",\"gpu\":\"%s\",\"pci\":\"%s\"}\n",
               mono_us(), prop.name, bus_id);
        fflush(stdout);
        return 0;
    }

    printf("{\"mono_us\":%lld,\"event\":\"start\",\"gpu\":\"%s\",\"pci\":\"%s\",\"sm\":\"%d.%d\",\"sms\":%d,\"mode\":\"%s\",\"seconds\":%d,\"duty\":%d,\"period_ms\":%d,\"pause_every_s\":%d,\"dma_mib\":%d}\n",
           mono_us(), prop.name, bus_id, prop.major, prop.minor, prop.multiProcessorCount,
           opt.mode.c_str(), opt.seconds, opt.duty, opt.period_ms, opt.pause_every_s, opt.dma_mib);
    fflush(stdout);

    const bool do_dma = (opt.mode == "dma-compute" || opt.mode == "pcie");
    const bool do_mma = (opt.mode == "dma-compute" || opt.mode == "pulse");
    const size_t bytes = (size_t)opt.dma_mib << 20;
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

    const int blocks = prop.multiProcessorCount * opt.grid_mult;
    const long long t_start = mono_us();
    const long long t_end = t_start + (long long)opt.seconds * 1000000LL;
    long long t_next_report = t_start + 5000000LL;
    long long t_next_pause = (opt.pause_every_s > 0)
                                 ? (t_start + (long long)opt.pause_every_s * 1000000LL)
                                 : (t_end + 1);
    long long batches = 0;

    while (mono_us() < t_end) {
        if (opt.pause_every_s > 0 && mono_us() >= t_next_pause) {
            printf("{\"mono_us\":%lld,\"event\":\"pause\",\"batches\":%lld,\"ms\":%d}\n",
                   mono_us(), batches, opt.pause_ms);
            fflush(stdout);
            long long gap = std::min((long long)opt.pause_ms * 1000LL, t_end - mono_us());
            sleep_us(gap);
            t_next_pause = mono_us() + (long long)opt.pause_every_s * 1000000LL;
            continue;
        }

        const long long t_period_end = std::min(t_end, mono_us() + (long long)opt.period_ms * 1000LL);
        const long long t_active_end = std::min(t_end, mono_us() + (long long)opt.period_ms * 10LL * opt.duty);

        do {
            ++batches;

            if (do_dma) {
                CUDA_OK(cudaMemcpyAsync(d_rx, h_in, bytes, cudaMemcpyHostToDevice, st_h2d));
                CUDA_OK(cudaMemcpyAsync(h_out, d_tx, bytes, cudaMemcpyDeviceToHost, st_d2h));
            }
            if (do_mma) {
                const int launches = (opt.mode == "pulse") ? 6 : 4;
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
                printf("{\"mono_us\":%lld,\"event\":\"progress\",\"elapsed_s\":%.1f,\"batches\":%lld,\"errors\":0}\n",
                       now, (double)(now - t_start) / 1e6, batches);
                fflush(stdout);
                t_next_report = now + 5000000LL;
            }
        } while (mono_us() < t_active_end);

        if (opt.duty < 100) {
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

static void usage(const char* prog) {
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  --gpu N              CUDA device index (default: 0)\n"
            "  --pci BDF            Select CUDA device by PCI Bus ID (e.g. 0000:02:00.0)\n"
            "  --mode M             dma-compute (default) | pulse | pcie\n"
            "  --seconds S          Total run time in seconds (default: 600)\n"
            "  --period-ms P        Duty-cycle period in ms (default: 20)\n"
            "  --duty D             On-time percentage 1..100 (default: 100 dma-compute/pcie, 60 pulse)\n"
            "  --pause-every S      Insert quiet gap every S seconds, 0=off (default: 52)\n"
            "  --pause-ms MS        Quiet gap duration in ms (default: 2000)\n"
            "  --dma-mib M          Pinned DMA buffer MiB per direction, power of 2 >=16 (default: 256)\n"
            "  --grid-mult G        Thread blocks per SM for compute kernel (default: 2 dma-compute, 1 pulse)\n"
            "  --verify             Run a quick single-batch CUDA compute + integrity check\n"
            "Linux built-in no-reboot GPU reset & 32 GiB BAR1 restoration (run via sudo):\n"
            "  --auto-recover       Automatically reset & restore GPU (no reboot) + re-verify if Xid 79 occurs\n"
            "  --recover-now        Immediately run no-reboot ACPI slot reset + BAR1 restore + CUDA verify\n"
            "  --dry-run-recover    Inspect GPU, bridge, FS/NIC safety, and ACPI PXP without changing anything\n"
            "  --bridge BDF         Override upstream Root Port BDF for recovery (default: auto-detected)\n"
            "  --acpi-pxp PATH      Override ACPI PowerResource path (default: <bridge_acpi>.PXP)\n"
            "  --hold S             Seconds to hold slot unpowered to clear WPR2 (default: 20)\n",
            prog);
}

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", flag); exit(2); }
            return argv[++i];
        };
        if (a == "--gpu") opt.gpu_idx = atoi(need("--gpu"));
        else if (a == "--pci") opt.pci_bdf = need("--pci");
        else if (a == "--bridge") opt.bridge_bdf = need("--bridge");
        else if (a == "--acpi-pxp") opt.acpi_pxp = need("--acpi-pxp");
        else if (a == "--mode") opt.mode = need("--mode");
        else if (a == "--seconds") opt.seconds = atoi(need("--seconds"));
        else if (a == "--period-ms") opt.period_ms = atoi(need("--period-ms"));
        else if (a == "--duty") opt.duty = atoi(need("--duty"));
        else if (a == "--pause-every") opt.pause_every_s = atoi(need("--pause-every"));
        else if (a == "--pause-ms") opt.pause_ms = atoi(need("--pause-ms"));
        else if (a == "--dma-mib") opt.dma_mib = atoi(need("--dma-mib"));
        else if (a == "--grid-mult") opt.grid_mult = atoi(need("--grid-mult"));
        else if (a == "--hold") opt.hold_s = atoi(need("--hold"));
        else if (a == "--verify") opt.verify_only = true;
        else if (a == "--auto-recover") opt.auto_recover = true;
        else if (a == "--recover-now") opt.recover_now = true;
        else if (a == "--dry-run-recover") opt.dry_run_recover = true;
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else { fprintf(stderr, "Unknown option: %s\n", argv[i]); usage(argv[0]); return 2; }
    }

    if (opt.mode != "dma-compute" && opt.mode != "pulse" && opt.mode != "pcie") {
        fprintf(stderr, "Invalid --mode '%s'\n", opt.mode.c_str());
        return 2;
    }
    if (opt.duty < 0) opt.duty = (opt.mode == "pulse") ? 60 : 100;
    if (opt.grid_mult < 0) opt.grid_mult = (opt.mode == "pulse") ? 1 : 2;
    if (opt.seconds < 1 || opt.period_ms < 5 || opt.duty < 1 || opt.duty > 100 ||
        opt.dma_mib < 16 || (opt.dma_mib & (opt.dma_mib - 1)) != 0 || opt.grid_mult < 1 || opt.hold_s < 1) {
        fprintf(stderr, "Invalid numeric argument (check --dma-mib is power of 2 >= 16).\n");
        return 2;
    }

#ifndef _WIN32
    if (opt.dry_run_recover) {
        return run_embedded_recovery(opt, true);
    }
    if (opt.recover_now) {
        if (run_embedded_recovery(opt, false) != 0) return 1;
        pid_t vpid = fork();
        if (vpid == 0) {
            drop_sudo_privs_if_possible();
            _Exit(run_cuda_worker(opt, true));
        }
        int vst = 0;
        waitpid(vpid, &vst, 0);
        return (WIFEXITED(vst) && WEXITSTATUS(vst) == 0) ? 0 : 1;
    }
    if (opt.auto_recover) {
        if (geteuid() != 0) {
            fprintf(stderr, "--auto-recover requires root (run with sudo).\n");
            return 2;
        }
        pid_t cpid = fork();
        if (cpid < 0) return 1;
        if (cpid == 0) {
            drop_sudo_privs_if_possible();
            _Exit(run_cuda_worker(opt, opt.verify_only));
        }
        int st = 0;
        waitpid(cpid, &st, 0);
        int code = WIFEXITED(st) ? WEXITSTATUS(st) : 1;
        if (code == 0) return 0;

        sleep_us(1500000LL);
        if (code == 10 && check_recent_xid79()) {
            printf("{\"mono_us\":%lld,\"event\":\"xid79_detected_starting_auto_recover\"}\n", mono_us());
            fflush(stdout);
            if (run_embedded_recovery(opt, false) != 0) {
                fprintf(stderr, "{\"mono_us\":%lld,\"event\":\"auto_recover_failed\"}\n", mono_us());
                return 20;
            }
            pid_t vpid = fork();
            if (vpid == 0) {
                drop_sudo_privs_if_possible();
                _Exit(run_cuda_worker(opt, true));
            }
            int vst = 0;
            waitpid(vpid, &vst, 0);
            if (WIFEXITED(vst) && WEXITSTATUS(vst) == 0) {
                printf("{\"mono_us\":%lld,\"event\":\"recovered_and_verified_no_reboot\"}\n", mono_us());
                fflush(stdout);
                return 10; // still signal non-zero that Xid 79 was reproduced
            }
            return 21;
        }
        return code;
    }
#else
    if (opt.auto_recover || opt.recover_now || opt.dry_run_recover) {
        fprintf(stderr, "Built-in ACPI slot reset is Linux-only.\n");
        return 2;
    }
#endif

    return run_cuda_worker(opt, opt.verify_only);
}
