#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Michael Wand
# Tier-1 (no kernel build) Linux mitigation for Blackwell PCIe Xid 79:
#   1. Installs stock NVIDIA RM registry DWORDs via /etc/modprobe.d/90-blackwell-xid79-fix.conf
#      (locks PCIe link speed at load, disables PMU Gen-switching / FLR / aggressive ASPM,
#       extends GSP heartbeat to 30s, disables RTD3 dynamic power management, while preserving
#       default ELPG/FGPG power gating).
#   2. Installs a udev rule (/etc/udev/rules.d/90-blackwell-pcie-d0.rules) keeping the
#      NVIDIA GPU (.0), its companion HDA audio function (.1), and its upstream Root Port
#      in D0 (power/control=on, d3cold_allowed=0).
#
# Usage:
#   sudo bash install_pcie_harden_rules.sh          # install
#   sudo bash install_pcie_harden_rules.sh --remove # uninstall
set -euo pipefail

MODCONF="/etc/modprobe.d/90-blackwell-xid79-fix.conf"
UDEVRULE="/etc/udev/rules.d/90-blackwell-pcie-d0.rules"

if [[ "${1:-}" == "--remove" ]]; then
    rm -f "$MODCONF" "$UDEVRULE"
    udevadm control --reload-rules || true
    echo "Removed $MODCONF and $UDEVRULE. Rebuild your initramfs (mkinitcpio/dracut/update-initramfs) and reboot."
    exit 0
fi

cat >"$MODCONF" <<'EOF'
# Blackwell (RTX 50-series) PCIe Xid 79 mitigation — stock nvidia-open options only.
# Locks PCIe link speed at load, disables PMU Gen-switching, FLR, and aggressive ASPM,
# disables RTD3 D3 transitions, and extends GSP heartbeat timeout (preserving ELPG/FGPG).
options nvidia NVreg_DynamicPowerManagement=0 NVreg_RegistryDwords="RMPcieLinkSpeed=0x80000000;RMPcieFLRPolicy=1;RMPcieGenSwitchOnPmu=0;RMPcieStickyGenSpeed=1;RMBifAggressiveAspm=0;RMEnableASPMAtLoad=0;RmGspRmHeartbeatTimeout=30000;RmGspRpcTimeoutGpuResetThreshold=6"
EOF

cat >"$UDEVRULE" <<'EOF'
# Keep NVIDIA GPU (.0), companion HDA audio function (.1), and their upstream PCIe bridge in D0.
# Match add|bind|change|move so initramfs boot handoff is covered and distro 71-nvidia.rules
# (which sets power/control=auto on ACTION=="add|bind") cannot override it.
ACTION=="add|bind|change|move", SUBSYSTEM=="pci", ATTR{vendor}=="0x10de", ATTR{class}=="0x030000|0x030200|0x040300", TEST=="power/control", ATTR{power/control}="on"
ACTION=="add|bind|change|move", SUBSYSTEM=="pci", ATTR{vendor}=="0x10de", ATTR{class}=="0x030000|0x030200|0x040300", TEST=="d3cold_allowed", ATTR{d3cold_allowed}="0"
ACTION=="add|bind|change|move", SUBSYSTEM=="pci", ATTR{vendor}=="0x10de", ATTR{class}=="0x030000|0x030200", RUN+="/bin/sh -c '[ -w /sys$devpath/../power/control ] && echo on > /sys$devpath/../power/control; [ -w /sys$devpath/../d3cold_allowed ] && echo 0 > /sys$devpath/../d3cold_allowed; true'"
EOF

if udevadm verify --help >/dev/null 2>&1; then
    udevadm verify "$UDEVRULE"
fi
udevadm control --reload-rules
udevadm trigger --action=change --subsystem-match=pci --attr-match=vendor=0x10de || true
udevadm settle || true

echo "Installed:"
echo "  $MODCONF"
echo "  $UDEVRULE"
echo "Live PCIe power state:"
for d in /sys/bus/pci/devices/*; do
    [ -f "$d/vendor" ] && [ "$(cat "$d/vendor" 2>/dev/null)" = "0x10de" ] || continue
    cls=$(cat "$d/class" 2>/dev/null || true)
    case "$cls" in 0x030000|0x030200|0x040300)
        bdf=$(basename "$d")
        echo "  $bdf (class=$cls): power/control=$(cat "$d/power/control" 2>/dev/null || echo n/a) d3cold_allowed=$(cat "$d/d3cold_allowed" 2>/dev/null || echo n/a)"
        case "$cls" in 0x030000|0x030200)
            pdir=$(dirname "$(readlink -f "$d")")
            pbdf=$(basename "$pdir")
            echo "    upstream $pbdf: power/control=$(cat "$pdir/power/control" 2>/dev/null || echo n/a) d3cold_allowed=$(cat "$pdir/d3cold_allowed" 2>/dev/null || echo n/a)"
        ;; esac
    ;; esac
done
echo "Next steps:"
echo "  1. Disable PCIe ASPM in BIOS, or add 'pcie_aspm=off pcie_port_pm=off' to your kernel boot command line."
echo "  2. Rebuild initramfs so early-loaded nvidia picks up $MODCONF (e.g. mkinitcpio -P / dracut --regenerate-all / update-initramfs -u)."
echo "  3. Reboot (or cleanly reload the nvidia kernel modules)."
