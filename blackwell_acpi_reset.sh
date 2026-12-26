#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Michael Wand
#
# Recover a Blackwell (RTX 50-series) GPU after an Xid 79 / GSP hang WITHOUT
# rebooting the host, and restore full Resizable BAR1 (e.g. 32 GiB).
#
# Why SBR / FLR / driver reload alone fail on Blackwell:
#   * After Xid 79, the PCIe link is down so in-band Secondary Bus Reset (SBR)
#     has no link to traverse.
#   * A GSP halt leaves WPR2 latched ("unexpected WPR2 already up, cannot
#     proceed with booting GSP"); only real PCIe slot power removal clears WPR2.
#   * Many desktop/workstation motherboards expose an ACPI PowerResource on the
#     GPU's upstream Root Port (e.g. \_SB.PC00.RP01.PXP) whose _OFF / _ON
#     methods physically remove and restore slot power via the acpi_call module.
#   * After rescan, udev often auto-binds `nvidia` before BAR1 is resized,
#     causing `resource1_resize` to fail with -EBUSY (stuck at 256 MiB). This
#     script releases an idle auto-bound `nvidia` stack first so full BAR1 is
#     restored cleanly.
#
# Requires: root, acpi_call kernel module (for ACPI power cycle), pciutils, psmisc.
# Always test with --dry-run first to verify your GPU, bridge, and ACPI path!
#
# Usage:
#   sudo bash blackwell_acpi_reset.sh --dry-run
#   sudo bash blackwell_acpi_reset.sh [--gpu 0000:02:00.0] [--bridge 0000:00:06.0] [--acpi-pxp '\_SB.PC00.RP01.PXP'] [--hold 20]

set -u
set -o pipefail

GPU=""
BRIDGE=""
ACPI_PXP=""
OFF_HOLD_S=20
DRY=0
FALLBACK=1

log() { printf '[%(%H:%M:%S)T] %s\n' -1 "$*"; }
die() { printf '[%(%H:%M:%S)T] FATAL: %s\n' -1 "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
    case "$1" in
        --gpu)         GPU="${2:-}"; shift 2 ;;
        --bridge)      BRIDGE="${2:-}"; shift 2 ;;
        --acpi-pxp)    ACPI_PXP="${2:-}"; shift 2 ;;
        --hold)        OFF_HOLD_S="${2:-20}"; shift 2 ;;
        --dry-run)     DRY=1; shift ;;
        --no-fallback) FALLBACK=0; shift ;;
        -h|--help)
            sed -n '1,27p' "$0"; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done

[ "$(id -u)" = 0 ] || die "must run as root"

# ------------------------------------------------------------- auto-discovery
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
        die "found ${#gpus[@]} NVIDIA GPUs (${gpus[*]}); pass --gpu 0000:xx:00.0 explicitly"
    fi
fi

if [ -z "$BRIDGE" ]; then
    if [ -e "/sys/bus/pci/devices/$GPU" ]; then
        BRIDGE=$(basename "$(dirname "$(readlink -f "/sys/bus/pci/devices/$GPU")")")
    else
        die "GPU $GPU is absent from sysfs; pass --bridge 0000:00:xx.x explicitly"
    fi
fi

GPU_BUS="${GPU%:*.*}"
GPU_SHORT="${GPU#0000:}"
BRIDGE_SHORT="${BRIDGE#0000:}"
AUD="${GPU%.*}.1"

if [ -z "$ACPI_PXP" ] && [ -f "/sys/bus/pci/devices/$BRIDGE/firmware_node/path" ]; then
    rp_acpi=$(cat "/sys/bus/pci/devices/$BRIDGE/firmware_node/path" 2>/dev/null || true)
    [ -n "$rp_acpi" ] && ACPI_PXP="${rp_acpi}.PXP"
fi

log "Target GPU=$GPU  Bridge=$BRIDGE  ACPI_PXP=${ACPI_PXP:-<unspecified>}"

# ---------------------------------------------------------------- preconditions
log "=== preconditions ==="
behind=$(ls /sys/bus/pci/devices/ 2>/dev/null | grep "^${GPU_BUS}:" | tr '\n' ' ')
case "$behind" in
    "$GPU $AUD "|"$GPU "|"") : ;;
    *) die "unexpected devices behind bus $GPU_BUS: '$behind'" ;;
esac
log "bus $GPU_BUS holds only the GPU (and optional HDA .1): OK"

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
log "no mounted filesystem or network interface sits behind $BRIDGE: OK"
log "GPU config vendor read: $(setpci -s "$GPU_SHORT" 00.w 2>/dev/null || echo '<absent>')"

# ---------------------------------------------------------------------- quiesce
log "=== quiesce ==="
RESTART_UNITS=""
for unit in nvidia-persistenced.service; do
    if systemctl is-active --quiet "$unit" 2>/dev/null; then
        log "stopping $unit (restarted at the end)"
        [ "$DRY" = 1 ] || systemctl stop "$unit"
        RESTART_UNITS="$RESTART_UNITS $unit"
    fi
done
sleep 1

if [ "$DRY" = 0 ]; then
    holders=$(fuser /dev/nvidia* 2>/dev/null | tr -s ' ')
    [ -z "$holders" ] || { ps -o pid,user,comm -p $holders 2>/dev/null; die "GPU still has open /dev/nvidia* clients; stop display manager/apps first"; }
fi
log "no remaining /dev/nvidia* clients: OK"

# ---------------------------------------------------------------- module unload
log "=== unload NVIDIA modules ==="
for m in nvidia_drm nvidia_modeset nvidia_uvm nvidia; do
    [ -d "/sys/module/$m" ] || continue
    [ "$DRY" = 1 ] && { log "DRY: modprobe -r $m"; continue; }
    timeout 45 modprobe -r "$m" || die "modprobe -r $m timed out; host reboot required"
    log "unloaded $m"
done

# --------------------------------------------------------- ACPI slot power cycle
acpi_call() {
    printf '%s\n' "$1" > /proc/acpi/call 2>/dev/null || return 1
    tr -d '\0' < /proc/acpi/call
}

log "=== ACPI slot power cycle ==="
if [ "$DRY" = 1 ]; then
    modprobe acpi_call 2>/dev/null || true
    if [ -e /proc/acpi/call ] && [ -n "$ACPI_PXP" ]; then
        log "DRY: ${ACPI_PXP}._STA -> $(acpi_call "${ACPI_PXP}._STA" || echo '<failed>')"
    else
        log "DRY: acpi_call or --acpi-pxp not ready (check DSDT/SSDT for Root Port PowerResource)"
    fi
    log "DRY: complete (no changes made)"
    exit 0
fi

modprobe acpi_call 2>/dev/null || true
if [ -e /proc/acpi/call ] && [ -n "$ACPI_PXP" ]; then
    [ -e "/sys/bus/pci/devices/$BRIDGE" ] && {
        log "removing bridge $BRIDGE from PCI tree"
        echo 1 > "/sys/bus/pci/devices/$BRIDGE/remove"
        sleep 3
    }
    sta=$(acpi_call "${ACPI_PXP}._STA" || true)
    log "PXP._STA before: ${sta:-<no answer>}"

    log "calling ${ACPI_PXP}._OFF"
    acpi_call "${ACPI_PXP}._OFF" >/dev/null
    log "PXP._STA after _OFF: $(acpi_call "${ACPI_PXP}._STA" || true)"

    log "holding ${OFF_HOLD_S}s with slot unpowered to clear WPR2"
    sleep "$OFF_HOLD_S"

    log "calling ${ACPI_PXP}._ON"
    acpi_call "${ACPI_PXP}._ON" >/dev/null
    log "PXP._STA after _ON: $(acpi_call "${ACPI_PXP}._STA" || true)"
    sleep 4

    log "rescanning PCI bus"
    echo 1 > /sys/bus/pci/rescan
    sleep 8
else
    [ "$FALLBACK" = 1 ] || die "acpi_call or --acpi-pxp unavailable and --no-fallback set"
    log "acpi_call or --acpi-pxp unavailable; attempting Secondary Bus Reset fallback"
fi

if [ ! -e "/sys/bus/pci/devices/$GPU" ] && [ "$FALLBACK" = 1 ]; then
    log "=== GPU still absent; trying Secondary Bus Reset fallback ==="
    [ -e "/sys/bus/pci/devices/$BRIDGE" ] || { echo 1 > /sys/bus/pci/rescan; sleep 3; }
    setpci -s "$BRIDGE_SHORT" BRIDGE_CONTROL=40:40 2>/dev/null || true
    sleep 0.1
    setpci -s "$BRIDGE_SHORT" BRIDGE_CONTROL=00:40 2>/dev/null || true
    sleep 3
    echo 1 > /sys/bus/pci/rescan
    sleep 6
fi

[ -e "/sys/bus/pci/devices/$GPU" ] || die "GPU did not re-enumerate; cold host power cycle required"

# ---------------------------------------------------------------- wait for POST
MAXSPEED=$(cat "/sys/bus/pci/devices/$BRIDGE/max_link_speed" 2>/dev/null || echo "")
log "waiting for GPU POST (target $MAXSPEED, up to 60s)"
posted=0
for i in $(seq 1 30); do
    vid=$(setpci -s "$GPU_SHORT" 00.w 2>/dev/null || true)
    sp=$(cat "/sys/bus/pci/devices/$GPU/current_link_speed" 2>/dev/null || true)
    if [ "$vid" = "10de" ] && { [ -z "$MAXSPEED" ] || [ "$sp" = "$MAXSPEED" ]; }; then
        sleep 2
        sp2=$(cat "/sys/bus/pci/devices/$GPU/current_link_speed" 2>/dev/null || true)
        if [ -z "$MAXSPEED" ] || [ "$sp2" = "$MAXSPEED" ]; then
            log "POSTed after ~$((i * 2))s: link $sp2, config $vid"
            posted=1
            break
        fi
    fi
    sleep 2
done
[ "$posted" = 1 ] || log "WARNING: link did not reach $MAXSPEED; continuing"

# ------------------------------------------------------- restore Resizable BAR1
rsz="/sys/bus/pci/devices/$GPU/resource1_resize"
if [ -w "$rsz" ]; then
    # udev often auto-binds nvidia during PCI rescan before we reach here,
    # causing resource1_resize to fail with -EBUSY (stuck at 256 MiB).
    if [ -L "/sys/bus/pci/devices/$GPU/driver" ] &&
       [ "$(readlink -f "/sys/bus/pci/devices/$GPU/driver")" = /sys/bus/pci/drivers/nvidia ]; then
        holders=$(fuser /dev/nvidia* 2>/dev/null | tr -s ' ')
        if [ -z "$holders" ]; then
            log "nvidia auto-bound during rescan; unloading idle stack before BAR1 resize"
            for m in nvidia_drm nvidia_modeset nvidia_uvm nvidia; do
                [ -d "/sys/module/$m" ] || continue
                timeout 45 modprobe -r "$m" || log "WARNING: could not unload auto-bound $m"
            done
        else
            log "WARNING: auto-bound nvidia already has clients ($holders); leaving BAR1 unchanged"
        fi
    fi
    want=$(( $(printf '%d' "0x$(cat "$rsz" 2>/dev/null)") ))
    top=-1; n=0; v=$want
    while [ "$v" -gt 0 ]; do
        [ $(( v & 1 )) -eq 1 ] && top=$n
        v=$(( v >> 1 )); n=$(( n + 1 ))
    done
    if [ "$top" -ge 0 ]; then
        if echo "$top" > "$rsz" 2>/dev/null; then
            log "BAR1 resized to 2^${top} MiB"
            echo 1 > /sys/bus/pci/rescan
            sleep 3
        else
            log "WARNING: BAR1 resize to 2^${top} MiB refused by kernel"
        fi
    fi
fi

# ---------------------------------------------------------- reload & verify
log "=== reloading NVIDIA stack ==="
modprobe nvidia && modprobe nvidia_uvm
modprobe nvidia_modeset 2>/dev/null || true
modprobe nvidia_drm     2>/dev/null || true
sleep 3
# Cycle nvidia_uvm so CUDA context creation recovers cleanly
timeout 30 modprobe -r nvidia_uvm 2>/dev/null || true
modprobe nvidia_uvm
sleep 2

if timeout 60 nvidia-smi -L; then
    log "RECOVERED: GPU enumerated cleanly without host reboot."
    log "BAR1 resource: $(sed -n '2p' "/sys/bus/pci/devices/$GPU/resource" 2>/dev/null || true)"
else
    dmesg 2>/dev/null | tail -40 | grep -q 'WPR2 already up' && log "WPR2 still latched -- ACPI slot power removal did not cut power"
    die "driver loaded but GPU did not enumerate; cold power cycle required"
fi

for unit in $RESTART_UNITS; do
    log "restarting $unit"
    systemctl reset-failed "$unit" 2>/dev/null || true
    systemctl start "$unit" || true
done
log "=== done ==="
