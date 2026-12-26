#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Michael Wand
# Tier-1 (no kernel build) Linux mitigation for Blackwell PCIe Xid 79:
#   1. Installs stock NVIDIA RM registry DWORDs via /etc/modprobe.d/90-blackwell-xid79-fix.conf
#      (locks PCIe link speed at load, disables PMU Gen-switching / FLR / aggressive ASPM,
#       extends GSP heartbeat to 30s, disables RTD3 dynamic power management).
#      Explicitly does NOT disable ELPG/FGPG or set RMPowerFeature=0x55455555.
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
# disables RTD3 D3 transitions, and extends GSP heartbeat timeout.
# WARNING: Do NOT set RMPowerFeature=0x55455555 or RMElpg=0 / RmLpwrSeqFgpg=0 on GeForce
# Blackwell cards — disabling ELPG/FGPG wastes +54-79W and worsens Xid 79 frequency.
options nvidia NVreg_DynamicPowerManagement=0 NVreg_RegistryDwords="RMPcieLinkSpeed=0x80000000;RMPcieFLRPolicy=1;RMPcieGenSwitchOnPmu=0;RMPcieStickyGenSpeed=1;RMBifAggressiveAspm=0;RMEnableASPMAtLoad=0;RmGspRmHeartbeatTimeout=30000;RmGspRpcTimeoutGpuResetThreshold=6"
EOF

cat >"$UDEVRULE" <<'EOF'
# Keep NVIDIA GPU (.0), companion HDA audio function (.1), and their upstream PCIe bridge in D0.
ACTION=="add|change", SUBSYSTEM=="pci", ATTR{vendor}=="0x10de", ATTR{class}=="0x030000|0x030200|0x040300", ATTR{power/control}="on", ATTR{d3cold_allowed}="0"
ACTION=="add|change", SUBSYSTEM=="pci", ATTR{vendor}=="0x10de", ATTR{class}=="0x030000|0x030200", RUN+="/bin/sh -c 'p=/sys$env{DEVPATH}/..; [ -w $p/power/control ] && echo on > $p/power/control; [ -w $p/d3cold_allowed ] && echo 0 > $p/d3cold_allowed; true'"
EOF

udevadm control --reload-rules
udevadm trigger --subsystem-match=pci --attr-match=vendor=0x10de || true

echo "Installed:"
echo "  $MODCONF"
echo "  $UDEVRULE"
echo "Next steps:"
echo "  1. Add 'pcie_aspm=off' to your kernel boot command line if BIOS ASPM cannot be disabled."
echo "  2. Rebuild initramfs so early-loaded nvidia picks up $MODCONF (e.g. mkinitcpio -P / dracut --regenerate-all / update-initramfs -u)."
echo "  3. Reboot (or cleanly reload the nvidia kernel modules)."
