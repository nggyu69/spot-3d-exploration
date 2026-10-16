#!/usr/bin/env python3
"""
coreio_velodyne_forward.py  --- RUN ON THE SPOT CORE I/O (sudo).

PASSIVELY taps the raw VLP-16 UDP stream (port 2368) via an AF_PACKET raw socket
-- exactly like the check script that already worked -- and streams each packet
over a local TCP port. Because it sniffs at the packet layer, it does NOT bind
2368 and does NOT steal packets from Boston Dynamics' velodyne_service / GraphNav.
It changes nothing on the robot.

The laptop reaches this TCP port through the SSH connection you already use:
    ssh -p 20022 -N -L 2369:127.0.0.1:2369 spot@$SPOT_IP

Wire format to the client: each packet = 2-byte big-endian length + raw payload.

Usage on the CORE I/O:
    sudo python3 /tmp/coreio_velodyne_forward.py            # listen 127.0.0.1:2369
    sudo python3 /tmp/coreio_velodyne_forward.py --port 2369
    sudo python3 /tmp/coreio_velodyne_forward.py --udp <LAPTOP_IP>:2368   # direct (only if a route to the laptop exists)
"""
import argparse
import socket
import struct
import sys
import time

DATA_PORT = 2368


def parse_udp_2368(frame):
    """Return the UDP payload if this ethernet frame is UDP dport 2368, else None."""
    if len(frame) < 42:
        return None
    etype = struct.unpack("!H", frame[12:14])[0]
    off = 14
    if etype == 0x8100:                 # VLAN
        etype = struct.unpack("!H", frame[16:18])[0]
        off = 18
    if etype != 0x0800:                 # IPv4 only
        return None
    if frame[off + 9] != 17:            # UDP only
        return None
    ihl = (frame[off] & 0x0F) * 4
    udp = off + ihl
    if len(frame) < udp + 8:
        return None
    if struct.unpack("!H", frame[udp + 2:udp + 4])[0] != DATA_PORT:
        return None
    return frame[udp + 8:]


def open_capture():
    try:
        s = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(0x0003))
    except (PermissionError, OSError) as e:
        print(f"FATAL: need root for AF_PACKET ({e}). Re-run with sudo.", file=sys.stderr)
        sys.exit(1)
    s.settimeout(1.0)
    return s


def serve_tcp(cap, host, port):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(1)
    print(f"[forward] capturing UDP {DATA_PORT}, waiting for TCP client on {host}:{port}")
    print(f"[forward] on the laptop:  ssh -p 20022 -N -L {port}:127.0.0.1:{port} spot@$SPOT_IP")
    while True:
        cli, addr = srv.accept()
        cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[forward] client connected from {addr}; streaming...")
        fwd = 0
        t0 = time.time()
        last = t0
        try:
            while True:
                try:
                    frame = cap.recv(65535)
                except socket.timeout:
                    continue
                payload = parse_udp_2368(frame)
                if payload is None:
                    continue
                cli.sendall(struct.pack("!H", len(payload)) + payload)
                fwd += 1
                now = time.time()
                if now - last >= 2.0:
                    print(f"[forward] {fwd/(now-t0):.0f} pkt/s forwarded ({fwd} total)")
                    last = now
        except (BrokenPipeError, ConnectionResetError, OSError) as e:
            print(f"[forward] client gone ({e}); waiting for next.")
            try:
                cli.close()
            except Exception:
                pass


def serve_udp(cap, dst):
    ip, port = dst.split(":")
    port = int(port)
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    print(f"[forward] capturing UDP {DATA_PORT}, re-sending raw payloads to {ip}:{port}")
    fwd = 0
    t0 = time.time()
    last = t0
    while True:
        try:
            frame = cap.recv(65535)
        except socket.timeout:
            continue
        payload = parse_udp_2368(frame)
        if payload is None:
            continue
        try:
            out.sendto(payload, (ip, port))
        except OSError as e:
            print(f"[forward] sendto failed ({e}); is there a route to {ip}?")
            time.sleep(1.0)
            continue
        fwd += 1
        now = time.time()
        if now - last >= 2.0:
            print(f"[forward] {fwd/(now-t0):.0f} pkt/s forwarded ({fwd} total)")
            last = now


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="TCP listen host (default 127.0.0.1 for SSH tunnel)")
    ap.add_argument("--port", type=int, default=2369, help="TCP listen port (default 2369)")
    ap.add_argument("--udp", default=None, help="instead of TCP, send raw payloads to ip:port (needs a route to the laptop)")
    args = ap.parse_args()
    cap = open_capture()
    if args.udp:
        serve_udp(cap, args.udp)
    else:
        serve_tcp(cap, args.host, args.port)


if __name__ == "__main__":
    main()
