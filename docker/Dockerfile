# syntax=docker/dockerfile:1.7
#
# spot-3d-exploration ROS 2 Humble stack image -- one image for the Isaac Sim path and the
# real-Spot path. Rebuilds only what the current pipelines use, from public images and
# upstream sources at recorded commits.
#
# STATUS: built and run in simulation on 2026-12-22 (docker/README.md section 8).
#
# Build from the REPO ROOT (the build context must contain stack/, real_robot/, tools/):
#   docker compose -f docker/compose.yaml build stack
# or
#   docker buildx build -f docker/Dockerfile -t spot-3d-exploration/stack:latest --load .
#
# Stages
#   venv          ROS Humble base + the mapper venv (/root/nvblox_venv, torch 2.9.1+cu128)
#   nvblox-build  adds the CUDA 12.8 compiler and builds nvblox + the nvblox_torch wheel
#                 against exactly the venv's torch (so the C++ ABI matches)
#   stack         final image: ROS runtime packages, Spot driver workspace, nvblox_torch,
#                 and the repo's runtime files flattened into /root/ (the scripts expect that)
#
# ---- What was checked, and how (read-only, against the running spot_container) ------------
#  * Base: spot_container is Ubuntu 22.04.5 + ROS Humble, built from the osrf ros:humble images
#    (ros-core -> ros-base -> desktop -> desktop-full; `docker history`). This image starts from
#    ros-base and adds only what the launchers use, so it is much smaller than desktop-full.
#  * apt: every package named below is installed in spot_container (`dpkg-query -W`) and has a
#    jammy candidate in its package lists (`apt-cache policy`). The ROS candidates are newer
#    patch builds than the installed ones (2026-04 vs 2026-02); apt installs the newest.
#  * Mapper venv: requirements-mapper.txt == `/root/nvblox_venv/bin/pip freeze` for all 97
#    pins; venv packages it leaves out are listed in that file. The mapper and the nvblox_torch
#    modules it reaches (mapper, sensor, constants, projective_integrator_types, layer, mesh,
#    sdf_query, indexing, lib.utils; AST import closure) import only torch, numpy, scipy, cv2,
#    matplotlib, open3d -- so nvblox_torch's other declared deps (timm, torchvision, einops,
#    transforms3d, imageio, nvtx) are not installed.
#  * nvblox: /root/nvblox = https://github.com/nvidia-isaac/nvblox.git @ 62ff8b4f (2026-05-08),
#    `git status` clean (no local modifications, so no nvblox patch). Configure flags copied
#    from its build/CMakeCache.txt (cmake 3.31.10, nvcc 12.8.93, g++ 11, Unix Makefiles).
#    nvblox_torch was installed non-editable from file:///root/nvblox/nvblox_torch (setuptools
#    82.0.1); the wheel carries libnvblox_lib.so + libpy_nvblox.so, whose NEEDED entries are
#    libcudart.so.12, libnppc/nppitc/nppim/nppidei.so.12, libunwind.so.8 and torch's libs
#    (`readelf -d`). The CUDA toolkit came from NVIDIA's jammy apt repo (cuda-toolkit-12-8);
#    nvcc IS needed, so the build stage installs the CUDA 12.8 compiler + dev libraries.
#    torch's cmake config only links cudart from the toolkit (CAFFE2_USE_CUFILE unset); the
#    dev-library list below is a superset kept from the validated full-toolkit build.
#  * Spot driver: /root/spot_ws/src/spot_ros2 = https://github.com/bdaiinstitute/spot_ros2.git
#    @ 37f99d22 (submodules ros_utilities dc8762c6, spot_description 079c78d8, spot_wrapper
#    c5d505c3, all clean). Its local diff == real_robot/spot_ros2/spot_ros2_local.patch
#    (byte-identical +/- lines). Its config == real_robot/spot_ros2/spot_ros_config.yaml with
#    the three credential lines removed. bosdyn-* 5.0.1 pip + 12 ros-humble-bosdyn-*
#    5.0.1-0jammy debs + ros-humble-proto2ros 1.0.0-0jammy + spot-cpp-sdk 5.0.1 installed.
#    requirements-spot-driver.txt == system `pip freeze` for every pin.
#  * spot_navigation / spot_mapping are install-only ament_cmake packages (build dep:
#    ament_cmake only); their exec deps (nav2_bringup, explore_lite, slam_toolbox, ...) are
#    not used by the shipped pipelines and are not installed.
#  * Credentials: spot_ros2 (python and C++) reads SPOT_IP / BOSDYN_CLIENT_USERNAME /
#    BOSDYN_CLIENT_PASSWORD from the environment before falling back to parameters.
#  * spot_ros2_control and its two dependencies are left out (only used with controllable:=true).
#    colcon needs --packages-ignore for that: with --packages-skip it still expects them installed.

ARG ROS_BASE=ros:humble-ros-base-jammy
# Parallel compile jobs. nvcc with 4 GPU targets needs ~2-3 GB RAM per job; raise it only on a
# machine with the memory for it (--build-arg BUILD_JOBS=12).
ARG BUILD_JOBS=4

############################################################################################
FROM ${ROS_BASE} AS venv
ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3-venv python3-pip \
 && rm -rf /var/lib/apt/lists/*

# The venv's own python is /usr/bin/python3.10 of this base, so it is only valid in images
# built FROM this stage (nvblox-build and stack both are). Ubuntu's ensurepip gives pip 22.0.2 /
# setuptools 59.6.0; the validated venv ran pip 26.1.2 / setuptools 82.0.1 / wheel 0.47.0.
COPY docker/requirements-mapper.txt /tmp/requirements-mapper.txt
RUN python3 -m venv /root/nvblox_venv \
 && /root/nvblox_venv/bin/pip install --no-cache-dir pip==26.1.2 setuptools==82.0.1 wheel==0.47.0 \
 && /root/nvblox_venv/bin/pip install --no-cache-dir -r /tmp/requirements-mapper.txt \
 && rm /tmp/requirements-mapper.txt

############################################################################################
FROM venv AS nvblox-build
ARG BUILD_JOBS

# nvidia-isaac/nvblox main @ 2026-05-08 (v0.0.10 + docs), the commit the validated mapper ran.
ARG NVBLOX_COMMIT=62ff8b4f9d9c1dc4ea90c49e4a4e2a3f96cf6f64
# Isaac Sim needs an RTX GPU, so cover the RTX generations: Turing 75, Ampere 86, Ada 89,
# Blackwell 120. The validated build was 120 only. Building for just your GPU is faster and
# smaller (e.g. --build-arg NVBLOX_CUDA_ARCHS="120").
ARG NVBLOX_CUDA_ARCHS="75;86;89;120"
# nvblox_torch's setup.py tags the wheel version with the CUDA major from this variable.
ENV CUDA_VERSION=12.8 \
    CUDA_HOME=/usr/local/cuda-12.8 \
    PATH=/usr/local/cuda-12.8/bin:${PATH}

# libunwind-dev: the validated glog (fetched by nvblox's cmake) found it and linked it, so
# libnvblox_lib.so needs libunwind.so.8 at run time; the stack stage installs libunwind8.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates wget gnupg git lsb-release \
      build-essential libpython3.10-dev libgtest-dev libunwind-dev \
 && wget -qO /tmp/cuda-keyring.deb \
      https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb \
 && dpkg -i /tmp/cuda-keyring.deb && rm /tmp/cuda-keyring.deb \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      cuda-nvcc-12-8 cuda-cudart-dev-12-8 cuda-cccl-12-8 cuda-nvrtc-dev-12-8 cuda-nvtx-12-8 \
      cuda-cupti-dev-12-8 cuda-profiler-api-12-8 cuda-driver-dev-12-8 \
      libnpp-dev-12-8 libcublas-dev-12-8 libcusparse-dev-12-8 libcurand-dev-12-8 \
      libcufft-dev-12-8 libcusolver-dev-12-8 \
 && rm -rf /var/lib/apt/lists/*

# cmake 3.31.10 = the version the validated build used (Ubuntu 22.04 ships 3.22). The validated
# build had it inside the mapper venv; a separate venv keeps it out of the final image.
RUN python3 -m venv /opt/buildtools \
 && /opt/buildtools/bin/pip install --no-cache-dir cmake==3.31.10

RUN git init -q /root/nvblox \
 && git -C /root/nvblox remote add origin https://github.com/nvidia-isaac/nvblox.git \
 && GIT_LFS_SKIP_SMUDGE=1 git -C /root/nvblox fetch -q --depth 1 origin ${NVBLOX_COMMIT} \
 && git -C /root/nvblox checkout -q FETCH_HEAD

# Same configure flags as the validated build (its CMakeCache.txt), except the GPU list.
# There is no GPU during `docker build`: TORCH_CUDA_ARCH_LIST (same list, "7.5;8.6;..." form)
# stops torch's cmake config from probing for one. nvblox_torch/cpp restores
# CMAKE_CUDA_ARCHITECTURES after find_package(Torch), so the list reaches every target.
RUN mkdir -p /root/nvblox/build && cd /root/nvblox/build \
 && export TORCH_CUDA_ARCH_LIST="$(echo "${NVBLOX_CUDA_ARCHS}" | sed -E 's/([0-9]+)([0-9])/\1.\2/g')" \
 && /opt/buildtools/bin/cmake .. \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_PYTORCH_WRAPPER=ON -DBUILD_RENDERER=OFF \
      -DBUILD_TESTING=OFF -DBUILD_BENCHMARKS=OFF -DBUILD_EXPERIMENTS=OFF \
      -DBUILD_SHARED_LIBS=OFF -DPRE_CXX11_ABI_LINKABLE=OFF -DUSE_SYSTEM_GTEST=ON \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
      -DCMAKE_CUDA_ARCHITECTURES="${NVBLOX_CUDA_ARCHS}" \
      -DPython3_EXECUTABLE=/root/nvblox_venv/bin/python \
      -DTorch_DIR=/root/nvblox_venv/lib/python3.10/site-packages/torch/share/cmake/Torch \
 && make -j"${BUILD_JOBS}"

# Package nvblox_torch like `pip install nvblox/nvblox_torch` did, as a wheel (no build
# isolation: uses the venv's setuptools 82.0.1, the validated wheel's generator), and fail the
# build if the two native libraries (symlinks into build/ in the source tree) are not inside it.
RUN cd /root/nvblox/nvblox_torch \
 && /root/nvblox_venv/bin/pip wheel --no-deps --no-build-isolation --no-cache-dir -w /wheels . \
 && /root/nvblox_venv/bin/python -c "import glob, sys, zipfile; \
names = zipfile.ZipFile(glob.glob('/wheels/nvblox_torch-*.whl')[0]).namelist(); \
need = ('lib/nvblox_torch/cpp/libpy_nvblox.so', 'lib/nvblox/libnvblox_lib.so'); \
miss = [n for n in need if not any(x.endswith(n) for x in names)]; \
sys.exit('native libraries missing from the wheel: %s' % miss if miss else 0)"

# libnvblox_lib.so needs the CUDA runtime + 4 NPP libraries at run time; torch's pip wheels
# do not ship NPP. Copy just those (symlinks preserved) instead of a CUDA runtime image.
# Its RUNPATH is /usr/local/cuda-12.8/lib64, where the stack stage puts them.
RUN mkdir -p /cudalibs \
 && cd /usr/local/cuda-12.8/targets/x86_64-linux/lib \
 && cp -a libcudart.so.12* libnppc.so.12* libnppitc.so.12* libnppim.so.12* libnppidei.so.12* /cudalibs/

############################################################################################
FROM venv AS stack
ARG BUILD_JOBS

# bdaiinstitute/spot_ros2 main @ 2026-01-27 (spot-sdk-4.0.0-233), submodules at the commits
# this revision pins; Boston Dynamics SDK 5.0.1 (what install_spot_ros2.sh uses at this commit).
ARG SPOT_ROS2_COMMIT=37f99d22cf1ed5ae54b2ab6774d5b4015ffb9b5e
ARG BOSDYN_VERSION=5.0.1

# ---- ROS + system packages actually started by the traced sim and real launchers ----------
#  sim  : nav2 controller_server (MPPI) + lifecycle_manager, pointcloud_to_laserscan,
#         static_transform_publisher / tf2_echo, rviz2, teleop_twist_keyboard, rclpy nodes
#         (system python: numpy, scipy.ndimage, tf2_geometry_msgs, sensor_msgs_py, nav2_msgs)
#  real : + velodyne driver/pointcloud (raw VLP-16 bypass), rtabmap_slam/rtabmap_sync/
#         rtabmap_viz (odom_source:=rtabmap use_camera:=true), Spot driver deps (rosdep below)
#  NOT the rtabmap_ros metapackage: it drags in rtabmap_demos (all of nav2_bringup) and
#  rtabmap_examples (librealsense2).
#  libunwind8: needed by libnvblox_lib.so (see nvblox-build). libgl1/libgomp1/libx11-6/libudev1:
#  open3d's pybind module needs libGL, libgomp, libX11, libudev (`readelf -d`; it bundles its own
#  libc++, libc++abi, libtbb).
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ros-humble-rviz2 \
      ros-humble-nav2-controller ros-humble-nav2-lifecycle-manager \
      ros-humble-nav2-mppi-controller ros-humble-nav2-costmap-2d ros-humble-nav2-msgs \
      ros-humble-pointcloud-to-laserscan \
      ros-humble-tf2-ros ros-humble-tf2-geometry-msgs ros-humble-sensor-msgs-py \
      ros-humble-teleop-twist-keyboard \
      ros-humble-velodyne \
      ros-humble-rtabmap-slam ros-humble-rtabmap-sync ros-humble-rtabmap-viz \
      python3-numpy python3-scipy \
      procps git wget ca-certificates libgl1 libgomp1 libx11-6 libudev1 libunwind8 \
 && rm -rf /var/lib/apt/lists/*

# ---- Spot driver (real robot only) -----------------------------------------------------------
# Upstream install_spot_ros2.sh, minus sudo / dbgsym packages / open3d / pytest:
#  * bosdyn_msgs bundle (ROS message packages generated from the BD protos, + proto2ros). The
#    .run is a makeself archive (upstream runs it with --nox11); it is unpacked with --noexec
#    and every .deb inside is installed. Its rosdep file maps the 14 bundle keys to nothing;
#    that file and its sources.list entry are written here verbatim (content copied from
#    spot_container's /etc/ros/rosdep/) rather than relying on the archive's internal layout.
#  * spot-cpp-sdk (C++ SDK for the C++ image/state publishers; static archives dropped after
#    the build, the .so files stay)
#  * pinned pip packages for spot_wrapper (docker/requirements-spot-driver.txt)
#  * the repo's local patch (velocity_cmd rejection log + RViz template) and driver config
#    (real_robot/spot_ros2/), placed where docs/REAL_ROBOT.md's launch command expects it.
# Credentials are NOT baked in: the driver reads BOSDYN_CLIENT_USERNAME / BOSDYN_CLIENT_PASSWORD
# / SPOT_IP from the environment at run time (compose passes them from .env).
COPY docker/requirements-spot-driver.txt /tmp/requirements-spot-driver.txt
COPY real_robot/spot_ros2/spot_ros2_local.patch real_robot/spot_ros2/spot_ros_config.yaml /tmp/spot_ros2_local/
RUN mkdir -p /tmp/bd && cd /tmp/bd \
 && wget -q https://github.com/bdaiinstitute/bosdyn_msgs/releases/download/${BOSDYN_VERSION}/ros-humble-bosdyn_msgs_${BOSDYN_VERSION}-jammy_amd64.run \
 && wget -q https://github.com/bdaiinstitute/spot-cpp-sdk/releases/download/v${BOSDYN_VERSION}/spot-cpp-sdk_${BOSDYN_VERSION}_amd64.deb \
 && bash ./ros-humble-bosdyn_msgs_${BOSDYN_VERSION}-jammy_amd64.run --noexec --nox11 --target /tmp/bd/bundle >/dev/null \
 && mapfile -t BUNDLE_DEBS < <(find /tmp/bd/bundle -name '*.deb' ! -name '*dbgsym*' | sort) \
 && [ "${#BUNDLE_DEBS[@]}" -gt 0 ] \
 && apt-get update \
 && apt-get install -y --no-install-recommends "${BUNDLE_DEBS[@]}" /tmp/bd/spot-cpp-sdk_${BOSDYN_VERSION}_amd64.deb \
 && for k in bosdyn-spot-cpp bosdyn_api_msgs bosdyn_auto_return_api_msgs bosdyn_autowalk_api_msgs \
             bosdyn_cmake_module bosdyn_graph_nav_api_msgs bosdyn_keepalive_api_msgs \
             bosdyn_log_status_api_msgs bosdyn_metrics_logging_api_msgs bosdyn_mission_api_msgs \
             bosdyn_msgs bosdyn_spot_api_msgs bosdyn_spot_cam_api_msgs proto2ros; do \
      printf '%s:\n  ubuntu: []\n' "$k"; done > /etc/ros/rosdep/bosdyn_msgs-bundle.yaml \
 && echo 'yaml file:///etc/ros/rosdep/bosdyn_msgs-bundle.yaml' \
      > /etc/ros/rosdep/sources.list.d/99-bosdyn_msgs-bundle.list \
 && pip3 install --no-cache-dir -r /tmp/requirements-spot-driver.txt \
 && mkdir -p /root/spot_ws/src && cd /root/spot_ws/src \
 && git clone -q https://github.com/bdaiinstitute/spot_ros2.git \
 && git -C spot_ros2 checkout -q ${SPOT_ROS2_COMMIT} \
 && git -C spot_ros2 submodule update -q --init --recursive \
 && git -C spot_ros2 apply /tmp/spot_ros2_local/spot_ros2_local.patch \
 && cp /tmp/spot_ros2_local/spot_ros_config.yaml spot_ros2/spot_driver/config/spot_ros_config.yaml \
 && cd /root/spot_ws \
 && rosdep update --rosdistro humble -q \
 && rosdep install -y -r -q --rosdistro humble --ignore-src \
      --dependency-types build --dependency-types buildtool \
      --dependency-types build_export --dependency-types exec \
      --skip-keys "bosdyn spot_ros2_control spot_wrapper" \
      --from-paths src/spot_ros2/spot_driver src/spot_ros2/spot_msgs src/spot_ros2/spot_common \
                   src/spot_ros2/spot_description src/spot_ros2/ros_utilities/synchros2 \
 && . /opt/ros/humble/setup.sh \
 && MAKEFLAGS="-j${BUILD_JOBS}" colcon build --event-handlers console_cohesion- \
      --parallel-workers 2 --packages-up-to spot_driver \
      --packages-ignore spot_ros2_control spot_hardware_interface spot_controllers \
      --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
 && rm -rf build log /root/.ros/rosdep /tmp/bd /tmp/spot_ros2_local /tmp/requirements-spot-driver.txt \
      /opt/spot-cpp-sdk/lib/*_static.a \
 && find src -name .git -prune -exec rm -rf {} + \
 && rm -rf /var/lib/apt/lists/*

# User-authored ROS packages from the repo. spot_navigation is required on the real path:
# spot_nvblox_mapping.launch.py resolves its share dir unconditionally and includes its
# launch/velodyne_bridge_composed.launch.py (raw VLP-16 on 127.0.0.1:2368 -> /velodyne_points).
COPY real_robot/ros_ws/src/ /root/spot_ws/src/
RUN cd /root/spot_ws && . /opt/ros/humble/setup.sh && . install/setup.sh \
 && colcon build --event-handlers console_cohesion- \
      --packages-select spot_navigation spot_mapping \
      --packages-ignore spot_ros2_control spot_hardware_interface spot_controllers \
      --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
 && test -f install/spot_navigation/share/spot_navigation/launch/velodyne_bridge_composed.launch.py \
 && rm -rf build log

# ---- nvblox_torch + the CUDA libraries it links ---------------------------------------------
# The wheel is bind-mounted from the build stage instead of COPYed, so it never becomes a layer.
COPY --from=nvblox-build /cudalibs/ /usr/local/cuda-12.8/lib64/
RUN --mount=type=bind,from=nvblox-build,source=/wheels,target=/tmp/wheels \
    /root/nvblox_venv/bin/pip install --no-cache-dir --no-deps /tmp/wheels/nvblox_torch-*.whl \
 && echo /usr/local/cuda-12.8/lib64 > /etc/ld.so.conf.d/cuda-12-8.conf && ldconfig

# ---- runtime files: the repo's script dirs flattened into /root/ -------------------------------
# Every launcher hard-codes /root/<file>, so they run unchanged. tools/ are the offline analysis
# scripts; the *_ztrue ground-truth height maps are what tools/digest.py and crest_probe*.py read.
COPY stack/mapper/ stack/nav/ stack/explorer/ stack/config/ stack/tests/ /root/
COPY real_robot/stack/ /root/
COPY tools/ /root/
COPY isaac_sim/assets/dune_ztrue.npy isaac_sim/assets/dune_small_ztrue.npy \
     isaac_sim/assets/dune_small_ztrue.json /root/
RUN mkdir -p /root/nav2x_logs /root/nvblox_mesh /root/wgf_logs \
 && printf '%s\n' \
      'source /opt/ros/humble/setup.bash' \
      '[ -f /root/spot_ws/install/setup.bash ] && source /root/spot_ws/install/setup.bash' \
      >> /root/.bashrc

# UDP-only FastDDS by default: correct for the Isaac path (cross-container, private /dev/shm).
# The real-robot compose service overrides it with the shared-memory large-message profile.
ENV RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_udp_only.xml \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display \
    QT_X11_NO_MITSHM=1
WORKDIR /root
# The launchers are run with `docker compose exec`; PID 1 just keeps the container alive
# (compose sets init: true so stopped nodes get reaped instead of piling up as zombies).
CMD ["sleep", "infinity"]
