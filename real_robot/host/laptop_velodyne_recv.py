#!/usr/bin/env python3
"""
laptop_velodyne_recv.py  --- RUN ON THE LAPTOP.

Connects (through the SSH tunnel) to the CORE I/O forwarder, reads the raw VLP-16
packets, reports the arriving packet rate, and (by default) re-injects each packet
as UDP to 127.0.0.1:2368 so a local `velodyne_driver` can consume it as if the
sensor were on this machine.

Prereq: in another terminal, open the tunnel:
    ssh -p 20022 -N -L 2369:127.0.0.1:2369 spot@$SPOT_IP
(and the forwarder running on the CORE I/O).

Usage:
    python3 laptop_velodyne_recv.py                  # count + re-inject to udp 127.0.0.1:2368
    python3 laptop_velodyne_recv.py --no-inject      # just measure the rate (proof of path)
    python3 laptop_velodyne_recv.py --src-port 2369 --udp 127.0.0.1:2368
"""
import argparse
import socket
import struct
import sys
import time


def recv_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-host", default="127.0.0.1", help="tunnel local host (default 127.0.0.1)")
    ap.add_argument("--src-port", type=int, default=2369, help="tunnel local port (default 2369)")
    ap.add_argument("--udp", default="127.0.0.1:2368", help="where to re-inject as UDP (default 127.0.0.1:2368)")
    ap.add_argument("--no-inject", action="store_true", help="only measure, do not re-inject")
    args = ap.parse_args()

    try:
        s = socket.create_connection((args.src_host, args.src_port), timeout=5)
    except OSError as e:
        print(f"FATAL: could not connect to {args.src_host}:{args.src_port} ({e}).")
        print("Is the SSH tunnel up and the CORE I/O forwarder running?")
        sys.exit(1)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    print(f"[recv] connected to forwarder via {args.src_host}:{args.src_port}")

    out = None
    if not args.no_inject:
        ip, port = args.udp.split(":")
        out = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (ip, int(port)))
        print(f"[recv] re-injecting raw packets as UDP -> {ip}:{port} (point velodyne_driver here)")

    pkts = 0
    nbytes = 0
    t0 = time.time()
    last = t0
    try:
        while True:
            hdr = recv_exact(s, 2)
            if hdr is None:
                print("[recv] forwarder closed the stream.")
                break
            (length,) = struct.unpack("!H", hdr)
            payload = recv_exact(s, length)
            if payload is None:
                print("[recv] truncated stream.")
                break
            pkts += 1
            nbytes += length
            if out is not None:
                out[0].sendto(payload, out[1])
            now = time.time()
            if now - last >= 2.0:
                dt = now - t0
                print(f"[recv] {pkts/dt:6.0f} pkt/s   {nbytes*8/dt/1e6:5.1f} Mbit/s   ({pkts} pkts)")
                last = now
    except KeyboardInterrupt:
        pass
    dt = max(time.time() - t0, 1e-6)
    print(f"\n[recv] total {pkts} pkts in {dt:.1f}s = {pkts/dt:.0f} pkt/s, {nbytes*8/dt/1e6:.1f} Mbit/s")
    print("[recv] expect ~749 pkt/s, ~7.5 Mbit/s if the full raw stream is getting through.")


if __name__ == "__main__":
    main()
