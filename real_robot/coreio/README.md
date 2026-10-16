# On-Spot Velodyne recording (CORE I/O) — for laptop-vs-source comparison

Record `/velodyne_points` **fully on the Spot CORE I/O** at the source rate (no WiFi), so it can be
compared against the laptop bag (which receives the same stream through the AF_PACKET tap → TCP → SSH →
WiFi path). Any deficit in the laptop bag = the cost of that path.

## Why a tap (not a direct driver)
BD's `velodyne_service` is bound to `0.0.0.0:2368` on the CORE I/O, so the velodyne driver **cannot bind
2368**. We reuse the proven **passive AF_PACKET tap** (`coreio_velodyne_forward.py`) — it never binds 2368
(safe for BD/GraphNav) — and re-inject raw payloads to `127.0.0.1:2370`, where the driver listens.

## Files
- `Dockerfile` — `ros:humble` + `ros-humble-velodyne` (+ the scripts). Build ON the CORE I/O (native arm64).
- `coreio_velodyne_forward.py` — the passive VLP-16 tap. The same script is the LIVE forwarder of the
  real-robot bring-up (`docs/REAL_ROBOT.md`); run it bare (no container) for that.
- `velodyne_record.launch.py` — composed driver on `:2370` → `/velodyne_points` (frame `spot/velodyne`).
- `coreio_record.sh` — orchestrates tap + driver + `ros2 bag record` inside the container.

## Build (on the CORE I/O)
```bash
# laptop -> CORE I/O (from the repo root; SPOT_IP from .env)
scp -P 20022 -r real_robot/coreio spot@$SPOT_IP:/tmp/coreio
# on the CORE I/O
ssh -p 20022 spot@$SPOT_IP
cd /tmp/coreio && docker build -t coreio_velorec -f Dockerfile .
```
(No CORE I/O internet? Build arm64 on the laptop with buildx and `docker load` the tar — see Dockerfile header.)

## Record (on the CORE I/O, while the robot is standing + Velodyne spinning)
```bash
# -v maps a CORE I/O dir WITH SPACE (~6 MB/s of bag); pick a real path (e.g. /data/bags)
docker run -it --rm --network host --cap-add NET_RAW -v /data/bags:/bags coreio_velorec \
    /opt/coreio/coreio_record.sh run_onspot 120        # 120 s; omit for Ctrl-C
docker run ... coreio_velorec bash -lc 'source /opt/ros/humble/setup.bash; ros2 bag info /bags/run_onspot'
```
Run the laptop `record_run.sh` **at the same time** so both capture the identical Velodyne run.

## Compare (on the laptop, in spot_container)
```bash
scp -P 20022 -r spot@$SPOT_IP:/data/bags/run_onspot ~/bags_coreio/      # pull the source bag
docker cp ~/bags_coreio/run_onspot spot_container:/root/bags/run_onspot
# compare_velodyne_bags.py was a one-off diagnostic and is NOT shipped in this repo.
docker exec spot_container bash -lc 'source /opt/ros/humble/setup.bash;
  python3 /root/compare_velodyne_bags.py /root/bags/run_onspot /root/bags/<laptop_bag>'
```
Reports scans, Hz, points/scan, dropped gaps for each, and the laptop-as-%-of-source delta.

## Notes
- Records **`/velodyne_points` only** — `/tf` and `/spot/odometry` come from `spot_driver` on the laptop,
  not the CORE I/O. For the lidar-fidelity comparison that's exactly what you want.
- The CORE I/O is on the payload LAN; reach it via `ssh -p 20022 spot@$SPOT_IP` (`sudo` works there).
- Disk: at ~10 Hz the bag is ~6 MB/s (~360 MB/min). Make sure the `-v` path has room.
