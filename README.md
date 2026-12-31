# Blackwell Xid 79 Reproducer & PCIe/RM Fix

Standalone CUDA reproducer (source + prebuilt Linux binary) and source-only Linux fix (plus Windows notes) for **NVIDIA Blackwell (RTX 50-series / GB20x) Xid 79 ("GPU has fallen off the bus")** on PCIe Gen5 links.

- **Source-only driver fix** — no prebuilt kernel module binaries are distributed here.
- **No performance loss** — keeps full **PCIe Gen5 x16 (32 GT/s)**, full clocks, and normal power gating (**ELPG/FGPG kept enabled**).

---

## Reproducing Xid 79 & How the Tool Works (also resets and restores the GPU without needing to reboot!)

This system hit **17 confirmed Xid 79 crashes in one week**, reproducibly dropping off the bus within **~2–4 minutes** under sustained CUDA compute + heavy pinned Host↔Device DMA workloads (and hitting Xid 79 at **132 s** on our standalone compute-pulse kernel). After applying the PCIe/RM fix below, Xid 79 stopped completely across extensive testing with **0** crashes, **0** PCIe replays, and **0** L0-to-Recovery transitions.

**How `blackwell_xid79_repro` works:** It is a single, zero-dependency C++17/CUDA program (Linux + Windows) with built-in Linux no-reboot GPU recovery:
- `--mode dma-compute` (default): models the sustained workload that crashed every ~2–4 minutes by driving concurrent bidirectional pinned Host↔Device PCIe DMA (`cudaMemcpyAsync` H2D + D2H across non-blocking streams) alongside SM80+/SM120 INT8 Tensor Core MMA streaming and periodic 2-second quiet pauses that provoke PCIe/PM state transitions.
- `--mode pulse`: the exact 20 ms duty-cycled (60% duty + 2 s pause) Tensor Core streaming kernel that triggered a standalone Xid 79 at **132 s**.
- `--auto-recover` (Linux, via `sudo`): runs the CUDA worker in a forked child so the parent never holds `/dev/nvidia*`. If Xid 79 occurs, the child exits immediately and the parent automatically performs an ACPI slot power cycle (clearing Blackwell's latched WPR2), restores full Resizable BAR1 (e.g. 32 GiB), reloads the driver stack, and verifies CUDA compute—**without rebooting**. You can also run `--dry-run-recover` (read-only check) or `--recover-now` on demand.

Every batch verifies exact deterministic DMA bytes and per-warp MMA sums so silent data/compute corruption is separated from bus loss.

Download the prebuilt static-`cudart` Linux binary (`blackwell_xid79_repro-linux-x86_64`, no CUDA Toolkit required) from [Releases](https://github.com/michaelw9999/blackwell-xid79-fix/releases/tag/v1.0.0) or build from source (`make`):

```bash
# Run reproducer with automatic no-reboot GPU recovery + BAR1 restore if Xid 79 hits:
sudo ./blackwell_xid79_repro --mode dma-compute --seconds 600 --pause-every 52 --dma-mib 256 --auto-recover

# Check your GPU/bridge/ACPI slot safety without changing anything:
sudo ./blackwell_xid79_repro --dry-run-recover
```

---

## Root Cause & Summary of Findings

**Root cause:** Under sustained compute and PCIe Gen5 DMA bursts, the stock Blackwell open driver leaves four competing PCIe/power-management paths active at the same time: the GPU's companion HDMI/HDA audio device (`.1`) can independently sleep into `D3hot` while the GPU (`.0`) is active, PMU/GSP firmware can still trigger dynamic PCIe link-speed/ASPM/L1SS transitions behind the OS, the driver explicitly skips GeForce RTX 50-series cards when widening PCIe Completion Timeouts (`kbifSetCompletionTimeout_GB202`), and Root Port/GPU Common Clock (`CommClk`) mismatches are left un-re-equalized. Together, those state transitions cause a healthy physical PCIe Gen5 link (with zero prior replays or errors) to drop abruptly within `<2 ms`, producing an instant Xid 79 ("GPU has fallen off the bus"). Locking PCIe link speed and `D0` state across the Root Port, GPU, and companion HDA audio, widening GeForce Completion Timeout, and masking GSP ASPM/L1SS—while keeping normal GPU power gating (`ELPG`/`FGPG`) enabled—eliminates the crash with zero performance loss.

Tested on Intel Core Ultra 9 285K (Root Port `8086:ae4d`) + RTX 5090 GB202 (`10de:2b85`), PCIe Gen5 x16, 32 GiB BAR1, Linux `7.3.8`, `nvidia-open` `620.85.02`:

1. **Physical link verified healthy (`pcilmr`):** Lanes `0, 7, 8, 10, 15` graded **Perfect** at idle (`W = 12.50 ps`, `H = 100 mV`, 0 errors), ruling out a static slot/pin/riser defect.
2. **Pre-fault telemetry (~2 ms PCIe config-space polling + 50 ms NVML PEX/L0-recovery counters):** Zero replays, zero L0-to-Recovery transitions, and zero PEX/AER/lane errors across every passing run—and right up to a sudden `<2 ms` cliff (`LnkSta 0x3105 → 0x3905 LT=1`, `RxErr+`, `LaneErrStat` burst) on failing runs, followed by `DLActive-`/`PresDet-` and an async CUDA error ~564 ms later.
3. **Controlled A/B results (same machine & workload, full PCIe Gen5 x16):**

| Configuration | Link | Outcome |
|---|---|---|
| **Before fix (17 Xid 79s in one week; stock PCIe/PM control)** (companion HDA `.1` entered `D3hot`) | Gen5 x16 | **Xid 79 within ~2–4 min** (controlled stock run: **229 s**, `LaneErr: 8,10,11,15`; standalone pulse kernel: **132 s**) |
| **Fixed PCIe/PM (full Gen5 x16)** | **Gen5 x16** | **PASS — 0 Xid 79 across extensive testing** |

---

## Repository Contents

| File | Purpose |
|---|---|
| `blackwell_xid79_repro.cu` | Cross-platform (Linux + Windows) standalone C++17 CUDA reproducer (`--mode dma-compute`, `--mode pulse`, `--mode pcie`) with built-in Linux no-reboot ACPI slot reset + 32 GiB BAR1 restore (`--auto-recover`, `--recover-now`, `--dry-run-recover`). |
| `Makefile` | Builds `blackwell_xid79_repro` with static `cudart` (defaults to `ARCH=sm_120`). |
| `install_pcie_harden_rules.sh` | **Tier-1 (zero kernel build)** Linux installer: applies stock RM registry DWORDs via `/etc/modprobe.d/90-blackwell-xid79-fix.conf` + `udev` rule keeping GPU (`.0`), companion HDA audio (`.1`), and upstream Root Port in `D0`. Reversible with `--remove`. |
| `blackwell_pcie_harden_620.85.02.patch` | **Tier-2 (complete source patch)** clean unified diff against upstream `NVIDIA/open-gpu-kernel-modules` `620.85.02` (`patch -p1 --fuzz=0`). |

Prebuilt Linux `x86_64` reproducer binary (`blackwell_xid79_repro-linux-x86_64` + `SHA256SUMS`, static `cudart` so no CUDA Toolkit install is needed) is available on the [Releases](https://github.com/michaelw9999/blackwell-xid79-fix/releases) page.

---

## 1. Running or Building the Reproducer

### Option 1: Prebuilt Linux Binary (No CUDA Toolkit Needed)
Download `blackwell_xid79_repro-linux-x86_64` from [Releases](https://github.com/michaelw9999/blackwell-xid79-fix/releases), verify `SHA256SUMS`, and run:

```bash
chmod +x blackwell_xid79_repro-linux-x86_64
./blackwell_xid79_repro-linux-x86_64 --mode dma-compute --seconds 600 --pause-every 52 --dma-mib 256
```

### Option 2: Build from Source (Linux or Windows)
```bash
# Linux (RTX 50-series / SM 120; override ARCH=sm_89 or sm_80 for older cards)
make
./blackwell_xid79_repro --mode dma-compute --seconds 600 --pause-every 52 --dma-mib 256

# Pure device compute-pulse mode (20 ms period, 60% duty + 2s pauses every 52s)
./blackwell_xid79_repro --mode pulse --seconds 300 --period-ms 20 --duty 60 --pause-every 52
```

Windows (Developer Command Prompt + CUDA Toolkit):
```cmd
nvcc -O3 -std=c++17 -arch=sm_120 -o blackwell_xid79_repro.exe blackwell_xid79_repro.cu
blackwell_xid79_repro.exe --mode dma-compute --seconds 600 --pause-every 52 --dma-mib 256
```

---

## 2. Installing the Linux Fix

### Tier 1 — Zero-Build Mitigation (Stock `nvidia-open`)

```bash
sudo bash install_pcie_harden_rules.sh
```

Then:
1. Disable PCIe ASPM in BIOS (or add `pcie_aspm=off pcie_port_pm=off` to your kernel boot command line).
2. Rebuild your initramfs so early-loaded `nvidia` picks up `/etc/modprobe.d/90-blackwell-xid79-fix.conf` (`mkinitcpio -P`, `dracut --regenerate-all`, or `update-initramfs -u`).
3. Reboot. (Uninstall anytime via `sudo bash install_pcie_harden_rules.sh --remove`.)

### Tier 2 — Complete Source Patch (`NVIDIA/open-gpu-kernel-modules` `620.85.02`)

Fixes four driver-level gaps stock modprobe parameters alone cannot address:
1. **`kernel_bif_gb202.c` (`kbifSetCompletionTimeout_GB202`):** Removes the `if (gpuIsGeforceBranded(pGpu)) return;` skip so GeForce RTX 50-series cards receive spec-maximum Completion Timeout widening (plus optional `TimeoutDis+` on `<=210 ms` Range-AB-only endpoints while keeping Root Port `1s–3.5s` CTO armed).
2. **`kernel_gsp.c`:** Masks `CHIPSET_L1SS_ENABLE=0` and `PCIE_FLAGS_UPSTREAM_L0S/L1_UNSUPPORTED=1` in GSP static config, and skips GSP-RM unload RPCs when `PDB_PROP_GPU_IS_LOST` is set.
3. **`nv-pci.c` / `nv.c` / `nv-linux.h`:** Locks companion HDA audio (`.1`), GPU (`.0`), and upstream Root Port in `D0` (`pm_runtime_forbid` + `pci_d3cold_disable`), syncs `CommClk+` when both ends advertise `SlotClk+`, clears ASPM/L1SS/unsupported ClockPM, clears Root Port `BWInt`/`AutBWInt` (`LBMIE`/`LABIE`, stopping `pcie_bwctrl` Root Port MSIs) and unused Root Port `PTM` when the GPU lacks PTM, runs one clean post-ReBAR Gen5 `PerformEqu=1` re-equalization (`NoEqualizationNeededDis+`), sets `HAWD`/`HASD`, and clears stale AER/lane/`LBMS`/`LABS` status bits.
4. **`osinit.c`:** Sets the Bit-0 RM PCIe/heartbeat defaults (`BlackwellPcieHarden=1` default), **preserving normal idle P8 downclocking and default ELPG/FGPG power gating**. Optional opt-in bits are available via `NVreg_RegistryDwords="BlackwellPcieHarden=..."`: `bit 2 (0x4)` diagnostic Gen4 cap; `bit 3 (0x8)` `DisableDynamicPstate=1`; `bit 4 (0x10)` `RMElpg=0`/`RmLpwrSeqFgpg=0`/`RmLpwrSysClkSd=0` without `RMPowerFeature=0x55455555` active power bloat (e.g. `25` / `0x19` for dedicated headless compute rigs; off by default).

```bash
git clone --depth 1 --branch 620.85.02 https://github.com/NVIDIA/open-gpu-kernel-modules.git
cd open-gpu-kernel-modules
patch -p1 < /path/to/blackwell-xid79-fix/blackwell_pcie_harden_620.85.02.patch
make modules -j$(nproc)
sudo make modules_install
sudo depmod -a
# Rebuild initramfs (mkinitcpio / dracut / update-initramfs) and reboot
```

---

## 3. Windows Notes

A permanent Windows fix requires NVIDIA's signed WDDM driver / GSP firmware. Windows users can test the closest reversible equivalents of Tier 1:
1. Disable **PCIe ASPM** in BIOS and set **Power Options → PCI Express → Link State Power Management = Off**.
2. Keep the GPU's **NVIDIA High Definition Audio (`.1`)** device from suspending into `D3hot` independently of the GPU.
3. **Advanced (untested on Windows — back up registry first):** NVIDIA's Windows RM reads the same DWORDs under `HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\000x`: `RMPcieLinkSpeed=0x80000000`, `RMPcieFLRPolicy=1`, `RMPcieGenSwitchOnPmu=0`, `RMPcieStickyGenSpeed=1`, `RMBifAggressiveAspm=0`, `RMEnableASPMAtLoad=0`, `RmGspRmHeartbeatTimeout=30000`, `RmGspRpcTimeoutGpuResetThreshold=6`.

---

## License & Attribution

Author: **Michael Wand** (`@michaelw9999`)  
License: MIT — see `LICENSE`.
