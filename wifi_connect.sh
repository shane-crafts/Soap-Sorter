#!/bin/bash
# wifi_connect.sh - keep the Pi on Wi-Fi.
#
# Runs forever (as a systemd service). While wlan0 is NOT connected it repeatedly:
#   1. makes sure the Wi-Fi radio is on and unblocked
#   2. rescans for networks
#   3. tries the SAVED networks that are currently in range, most recently used first
# and it stops trying (just keeps watching) as soon as it is connected. If the connection drops
# later (hotspot sleeps, router reboots, moved rooms) it starts scanning again.
#
# Only networks already saved in NetworkManager are used (it cannot invent passwords).
# Add one with:  sudo nmcli device wifi connect "NAME" password "PASS"
#
# Usage:  wifi_connect.sh            run forever
#         wifi_connect.sh --once     one attempt, exit 0 if connected, 1 if not (for testing)

CHECK_EVERY=15      # seconds between checks while connected
RETRY_EVERY=8       # seconds between scan/connect attempts while disconnected
SCAN_WAIT=5         # seconds to let a rescan finish
IFACE="${WIFI_IFACE:-wlan0}"

log() { echo "[wifi_connect] $*"; }

connected() {
    # true when the Wi-Fi interface is connected AND has an IPv4 address
    [ "$(nmcli -g GENERAL.STATE device show "$IFACE" 2>/dev/null | cut -d' ' -f1)" = "100" ] &&
        ip -4 addr show "$IFACE" 2>/dev/null | grep -q 'inet '
}

saved_wifi_by_recent_use() {
    # prints saved Wi-Fi connection names, most recently used first
    nmcli -t -f NAME,TYPE connection show | awk -F: '$NF=="802-11-wireless"{sub(/:802-11-wireless$/,""); print}' |
    while IFS= read -r name; do
        ts=$(nmcli -g connection.timestamp connection show "$name" 2>/dev/null)
        printf '%s\t%s\n' "${ts:-0}" "$name"
    done | sort -rn | cut -f2-
}

try_connect() {
    rfkill unblock wifi 2>/dev/null
    nmcli radio wifi on 2>/dev/null
    nmcli device wifi rescan ifname "$IFACE" 2>/dev/null
    sleep "$SCAN_WAIT"

    local visible
    visible=$(nmcli -t -f SSID device wifi list ifname "$IFACE" 2>/dev/null | sed 's/\\:/:/g' | sort -u)
    if [ -z "$visible" ]; then
        log "scan found no networks"
        return 1
    fi

    local name ssid
    while IFS= read -r name; do
        [ -z "$name" ] && continue
        ssid=$(nmcli -g 802-11-wireless.ssid connection show "$name" 2>/dev/null)
        [ -z "$ssid" ] && continue
        if printf '%s\n' "$visible" | grep -Fxq -- "$ssid"; then
            log "'$ssid' is in range - connecting (saved as '$name')"
            if nmcli --wait 25 connection up id "$name" ifname "$IFACE" >/dev/null 2>&1 && connected; then
                log "connected to '$ssid', IP $(ip -4 -o addr show "$IFACE" | awk '{print $4}')"
                return 0
            fi
            log "could not connect to '$ssid' (wrong password or out of range) - trying the next one"
        fi
    done < <(saved_wifi_by_recent_use)

    log "no saved network is in range / connectable (saw: $(printf '%s' "$visible" | tr '\n' ',' | sed 's/,$//'))"
    return 1
}

if [ "$1" = "--once" ]; then
    connected && { log "already connected: $(nmcli -g GENERAL.CONNECTION device show "$IFACE")"; exit 0; }
    try_connect && exit 0 || exit 1
fi

log "started; keeping $IFACE connected"
was_connected=""
while true; do
    if connected; then
        if [ "$was_connected" != "yes" ]; then
            log "online: $(nmcli -g GENERAL.CONNECTION device show "$IFACE"), $(ip -4 -o addr show "$IFACE" | awk '{print $4}')"
            was_connected="yes"
        fi
        sleep "$CHECK_EVERY"
    else
        if [ "$was_connected" != "no" ]; then
            log "NOT connected - scanning until a saved network is found"
            was_connected="no"
        fi
        try_connect || sleep "$RETRY_EVERY"
    fi
done
