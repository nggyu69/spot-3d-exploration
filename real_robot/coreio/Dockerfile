# CORE I/O on-Spot velodyne recorder. BUILD ON THE CORE I/O (native arm64 — the Jetson):
#   the stock `ros:humble` base is multi-arch, so building here pulls the arm64 variant automatically.
#
#   (build context = this dir; coreio_velodyne_forward.py must be copied in next to this Dockerfile)
#   docker build -t coreio_velorec -f Dockerfile .
#   docker run -it --rm --network host --cap-add NET_RAW -v /data/bags:/bags coreio_velorec \
#       /opt/coreio/coreio_record.sh myrun 120
#
# No CORE I/O internet? Build arm64 ON THE LAPTOP and transfer the image (confirm arch first: `uname -m`
# on the CORE I/O must say aarch64). A plain x86 `docker build` will NOT run there (exec format error).
#   docker run --privileged --rm tonistiigi/binfmt --install arm64     # once: register qemu emulation
#   docker buildx build --platform linux/arm64 -t coreio_velorec --load .
#   docker save coreio_velorec | gzip > coreio_velorec.tar.gz          # ~0.5 GB
#   scp -P 20022 coreio_velorec.tar.gz spot@$SPOT_IP:/tmp/
#   ssh -p 20022 spot@$SPOT_IP 'gunzip -c /tmp/coreio_velorec.tar.gz | docker load'
# ros-base (NOT ros-core) — it already includes rosbag2, ros2launch, rclcpp_components, ros2cli.
# Then add the velodyne driver/pointcloud + the sqlite3 bag storage plugin.
FROM ros:humble-ros-base

RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-humble-velodyne \
        ros-humble-rosbag2-storage-default-plugins \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /opt/coreio /bags
COPY coreio_velodyne_forward.py velodyne_record.launch.py coreio_record.sh /opt/coreio/
RUN chmod +x /opt/coreio/coreio_record.sh

WORKDIR /bags
ENTRYPOINT ["/bin/bash"]
