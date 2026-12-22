# File manifest

Every shipped file (except `docs/`, `docker/` and the top-level README/.gitignore/.env.example),
with its md5 and where it was copied from. Generated 2026-10-16 while assembling the repo.

* **spot_container:/root/** — taken from the live stack container, i.e. the version that RAN. The
  "vs source" column compares against the container's copy at assembly time. Host mirrors
  (`~/handoff/spot/realbot_port/`, `realbot_port/nav2x/`, `~/handoff/spot/nvblox_live/`) were
  checked and match wherever they exist.
* **host-only** — files that existed only on the development host (tests, offline analysis).
* **identical** — byte-for-byte the source. **CHANGED for repo** — edited in this repo only, for
  one of the reasons below; the originals were never touched.

Verify a checkout: `md5sum -c` against the table, or inside the stack container
`md5sum /root/<file>`.

## Files changed for the repo (and why)

| file | change |
|---|---|
| `isaac_sim/run_isaac_stack_v6.sh` | host paths (`/home/<user>/docker/isaac-sim-6/...`) replaced by `REPO_ROOT`, `ASSETS_DIR` (default `isaac_sim/assets`), `ISAAC_CACHE_DIR` (default `~/.cache/spot-3d-exploration/isaac-sim-6`), `LOG_DIR` (default `logs/isaac`); missing cache dirs are created (`chmod 777`, the image is rootless) instead of aborting. Launch logic unchanged. |
| `isaac_sim/smoke/run6.sh` | same path change; mounts its own folder at `/work` read-only. |
| `real_robot/stack/spot_nvblox_mapping.launch.py` | **credential redaction**: `graphnav_hostname/username/password` defaults (robot IP, username, plaintext password) now read `SPOT_IP` / `BOSDYN_CLIENT_USERNAME` / `BOSDYN_CLIENT_PASSWORD` from the environment. Only the `graphnav` branch uses them. |
| `real_robot/ros_ws/src/spot_navigation/launch/spot_fast_mapping.launch.py` | same credential redaction; robot IP in a comment -> `$SPOT_IP`; host path in a comment -> repo path. |
| `real_robot/ros_ws/src/spot_navigation/scripts/graphnav_map_publisher.py` | credential redaction: `hostname`/`username` parameter defaults (robot IP, username) -> env vars. |
| `real_robot/coreio/README.md`, `real_robot/coreio/Dockerfile`, `real_robot/coreio/coreio_velodyne_forward.py`, `real_robot/host/laptop_velodyne_recv.py` | robot IP and laptop IP in comments/usage text/one printed hint -> `$SPOT_IP` / `<LAPTOP_IP>`; README build steps point at repo paths. No logic change. |
| `real_robot/spot_ros2/spot_ros_config.yaml` | the deployed driver config with the `username` / `password` / `hostname` lines removed (spot_ros2 reads them from the environment). |
| `real_robot/stack/run_explorer_real.sh` | runs `EXPLORER_PY` (default `/root/nvblox_explorer_latchfix.py`, the variant the sim uses) instead of the hard-coded `/root/nvblox_explorer.py`; `EXPLORER_PY=/root/nvblox_explorer.py` restores the deployed behaviour. Parameters unchanged. |
| `stack/tests/test_floor_band.py` | default source path: author's host path -> `/root/nvblox_live_v2.py`. |
| `stack/tests/test_nav2x_stall_escape.py` | imports the module from its own directory instead of the author's host path. |
| `tools/analyze_ab.py`, `tools/compare_runs.py`, `tools/crest_map_defect.py` | episode archive root: author's host path -> `$EPISODE_ARCHIVE` (default `./episodes`). |

New files written for the repo: `stack/tests/run_tests.sh`, `real_robot/spot_ros2/spot_ros2_local.patch`
(generated with `git diff` from the container's spot_ros2 checkout),
`training/isaaclab_v2.3.2_spot_rough.patch` (generated from the IsaacLab fork; applies cleanly to
`v2.3.2` and reproduces the fork byte-for-byte), the docs.

`stack/tests/nvblox_explorer.py.with-visitmark{,2,3}` are historical explorer snapshots from
`spot_container:/root/`, used only as fixtures by the AST suites.

| file | bytes | md5 | taken from | vs source |
|---|---:|---|---|---|
| `isaac_sim/assets/Velodyne_VLP16.json` | 1,222 | `d374d1d0d878a88cc48826f35f5f0f6c` | ~/docker/isaac-sim-6/assets/ | identical |
| `isaac_sim/assets/Velodyne_VLP16.usd` | 5,907 | `fad1cbd64dfa1d68e0f229cd9c5df5e3` | ~/docker/isaac-sim-6/assets/ | identical |
| `isaac_sim/assets/Velodyne_VLP16_v6.usda` | 11,099 | `4290f97194274d757d5e113bc04c08de` | ~/docker/isaac-sim-6/assets/ | identical |
| `isaac_sim/assets/dune_small_ztrue.json` | 2,371 | `b9dc413362e2d8fc3c663494d6cc7a47` | ~/docker/isaac-sim-6/assets/ | identical |
| `isaac_sim/assets/dune_small_ztrue.npy` | 65,092 | `4a82f970b9241213938ba9268c3bc961` | spot_isaac/ | identical |
| `isaac_sim/assets/dune_world.usd` | 4,662,850 | `e33625639940e2141a7d931e360e3733` | ~/docker/isaac-sim-6/assets/ | identical |
| `isaac_sim/assets/dune_world_small.usd` | 1,544,873 | `243f5a7ef59c510f4b771a788cc75a3b` | ~/docker/isaac-sim-6/assets/ | identical |
| `isaac_sim/assets/dune_ztrue.npy` | 195,492 | `e5bdbe4284b0cdc6aa2400802d6e3a40` | realbot_port/ | identical |
| `isaac_sim/assets/fastdds_udp_only.xml` | 765 | `f230e26ef15696d86e303fb82105c2d4` | ~/docker/isaac-sim-6/assets/ | identical |
| `isaac_sim/assets/policy_stage1c.pt` | 775,442 | `9fda28ad9b6063399d84422e70f8be99` | ~/docker/isaac-sim-6/assets/ | identical |
| `isaac_sim/assets/policy_stage1d.pt` | 775,442 | `55687d17055de925efa98109edfa059b` | ~/docker/isaac-sim-6/assets/ | identical |
| `isaac_sim/assets/ramp_world.usd` | 16,330 | `3955742700c9d6486556946b91cbf10a` | ~/docker/isaac-sim-6/assets/ | identical |
| `isaac_sim/run_isaac_stack_v6.sh` | 9,084 | `7058020c07e6641bad7f7eef3bee2b91` | spot_isaac/ | CHANGED for repo (source af0888ca) |
| `isaac_sim/smoke/hello6.py` | 2,150 | `6b0b68820b09f9b542f4f5977a644645` | ~/docker/isaac-sim-6/ | identical |
| `isaac_sim/smoke/run6.sh` | 1,312 | `bec9bedac508598d4bc5b61bd4ae7906` | ~/docker/isaac-sim-6/ | CHANGED for repo (source e772046a) |
| `isaac_sim/spot_lidar_ros2_v6.py` | 42,033 | `752e26d575fcde0d209b0fc034b2fa43` | spot_isaac/ | identical |
| `isaac_sim/spot_policy_v51.py` | 21,972 | `c4bf9a679773d3c6f5fb07c6d9b8b113` | spot_isaac/ | identical |
| `isaac_sim/worlds/dune_world.py` | 41,208 | `e9c53575d4b60d9e98f3f6368c09b9b6` | spot_isaac/ | identical |
| `isaac_sim/worlds/dune_world_small.py` | 52,362 | `bdcf3bea9511d2987fc1226635ad001e` | spot_isaac/ | identical |
| `isaac_sim/worlds/ramp_world.py` | 60,526 | `8b190081f41388ece3ffd310f51db3e5` | spot_isaac/ | identical |
| `real_robot/coreio/Dockerfile` | 1,689 | `412f12d700a73a5a4e729a75efa2daca` | handoff/spot/coreio/ | CHANGED for repo (source 282c3fce) |
| `real_robot/coreio/README.md` | 3,105 | `67ceb49ab50bff4ace7b954a8c7f0af4` | handoff/spot/coreio/ | CHANGED for repo (source cea1926c) |
| `real_robot/coreio/coreio_record.sh` | 1,792 | `05a3b30bc83e7f9235bb5026e080a77d` | handoff/spot/coreio/ | identical |
| `real_robot/coreio/coreio_velodyne_forward.py` | 4,935 | `42feb98e013ee7362a2a380f14ee77d4` | handoff/spot/coreio/ | CHANGED for repo (source 3a7f4439) |
| `real_robot/coreio/velodyne_record.launch.py` | 2,580 | `ba21c4dfb6d81de43e512e14662d2a0c` | handoff/spot/coreio/ | identical |
| `real_robot/host/laptop_velodyne_recv.py` | 3,318 | `b52ee1dd3e14ef02e66c2a9cc75d05a9` | handoff/spot/ | CHANGED for repo (source eec91c1a) |
| `real_robot/legacy_cmu/cmu_nav_bridge.py` | 42,467 | `af5597619928932b711ffa1b53180a29` | spot_container:/root/ | identical |
| `real_robot/legacy_cmu/run_cmu_nav_real.sh` | 8,062 | `5ca0d0a658594cd7f1d9f5ff1d55183f` | spot_container:/root/ | identical |
| `real_robot/legacy_cmu/stop_forensics.py` | 5,484 | `08a66717e858ca30e763839b6057c2a1` | spot_container:/root/ | identical |
| `real_robot/ros_ws/src/spot_mapping/CMakeLists.txt` | 187 | `4616d1bcc95c8f5b8d4df05ec04315ab` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_mapping/config/pointcloud_to_laserscan.yaml` | 575 | `e08b39bdd76aebc9512e1ea697c19ee9` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_mapping/config/rtabmap_params.yaml` | 2,184 | `d1a4dbb01fb5b6b8cbbf4168029278ac` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_mapping/config/slam_toolbox_params.yaml` | 2,021 | `79afae1fe23e3c07f73a8a4eac77537e` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_mapping/launch/spot_3d_mapping.launch.py` | 5,005 | `014eaf549f615fc1df62c44ab179ad49` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_mapping/launch/spot_mapping.launch.py` | 3,996 | `e4cfd880deb0490478129feb1cd56818` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_mapping/package.xml` | 726 | `3517e442bc8bf10080bdff209f952704` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_mapping/rviz/mapping.rviz` | 8,719 | `7de98eb9712983a4483587bc9e019ed3` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_mapping/rviz/mapping_3d.rviz` | 3,199 | `1a8dad1e26cdaae8131daf05c193499a` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_mapping/rviz/mapping_compare.rviz` | 3,310 | `270320527ec47424e202fe25ee777338` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_mapping/rviz/mapping_fastlio.rviz` | 3,203 | `28c43b3790b0a065d6b60dc45b0d464c` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_mapping/rviz/mapping_legodom.rviz` | 3,211 | `90c369dc2de21dcf62911d7905ea79ca` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_mapping/rviz/mapping_vision.rviz` | 3,205 | `6c20e61670c1125271dacb73be4abf9b` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/CMakeLists.txt` | 531 | `31ace93dc5655f0aff0b7132a3989286` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/config/explore_params.yaml` | 373 | `64eb0c18e89b620fdf36711aacbcde64` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/config/fastdds_largemsg.xml` | 1,393 | `757cc452b0558d4b2d4779bb15d72dfd` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/config/fastlio_spot_vlp16.yaml` | 5,593 | `01ddad7d40f921237f7cce8e4ac39e94` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/config/nav2_params.yaml` | 9,485 | `f977b9d6dfa3511914e7efe345aa4f71` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/config/pointlio_spot_vlp16.yaml` | 6,380 | `33872fb7496b1a012aec94cf0fae45d2` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/config/rtabmap_3d_params.yaml` | 2,876 | `9a8407c2d420e0909b4ebd88b45dcc64` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/launch/autonomous_exploration.launch.py` | 4,318 | `8b5bb4398debecb70441337fb47c8e72` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/launch/explore.launch.py` | 1,430 | `1f8f1e4ebb29b06dffa671750f8a601c` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/launch/nav2.launch.py` | 3,481 | `555efc013851223b5ef9e4842e19b2ab` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/launch/spot_3d_mapping.launch.py` | 9,779 | `8591d35b96447989a1ff0e1e17b8f3ec` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/launch/spot_fast_mapping.launch.py` | 17,799 | `3d38084225ad4e8bce787a5143a584e3` | spot_container:/root/spot_ws/src/ | CHANGED for repo (deployed a421bf56) |
| `real_robot/ros_ws/src/spot_navigation/launch/velodyne_bridge_composed.launch.py` | 2,980 | `964d95d631fe1919e4ebb23271f1bccb` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/package.xml` | 1,656 | `56b9cbb3f9b6ac9584deec0b11222bac` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/scripts/cloud_assembler.py` | 13,087 | `76f68707bd707317340ac6c833e96974` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/scripts/cuvslam_odometry.py` | 24,047 | `6814cd7438e90dc3b9eaa05c0067bac4` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/scripts/cuvslam_rgbd_odometry.py` | 19,789 | `5040324d789d4fac8c568368ed1f2b54` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/scripts/fastlio_to_tf.py` | 11,205 | `d216286ea4a47c33d5dbc25c156e4437` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/scripts/graphnav_map_publisher.py` | 18,522 | `0785e9f54c462d3cd51080161472b19c` | spot_container:/root/spot_ws/src/ | CHANGED for repo (deployed 1efc6748) |
| `real_robot/ros_ws/src/spot_navigation/scripts/graphnav_odometry.py` | 8,375 | `6ce17747a1e4de19024947aa5fd7cd3c` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/scripts/kiss_cloud_prep.py` | 14,711 | `d2050731948475d1d45fe7d8724ea047` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/scripts/nvblox_explorer.py` | 50,400 | `8598929b0808e68bf16d2d4ed1688c12` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/scripts/pointcloud_merger.py` | 14,434 | `ef69b97b730ce05eb516e6c99be41903` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/ros_ws/src/spot_navigation/scripts/tf_freshener.py` | 2,835 | `8e3b790183cfa6c8c74dbd7a8c36ebd3` | spot_container:/root/spot_ws/src/ | identical |
| `real_robot/spot_ros2/spot_ros2_local.patch` | 12,595 | `176cec70ff88d32e3aa412cff2b4c15b` | new in repo | new |
| `real_robot/spot_ros2/spot_ros_config.yaml` | 3,269 | `e62d58ee7024e7d5d50df4cce783ad82` | new in repo | new |
| `real_robot/stack/nav2r_click_goal.py` | 3,098 | `d43b541ec2b71c06ca5fd56d836810a3` | spot_container:/root/ | identical |
| `real_robot/stack/nav2r_cloud_merge.py` | 16,883 | `08ce4c20aab3533d78c8e76be973d701` | spot_container:/root/ | identical |
| `real_robot/stack/nav2r_forensics.py` | 9,562 | `daae0a002dcf4e6d6684b8b596a8b7c8` | spot_container:/root/ | identical |
| `real_robot/stack/nav2r_goal_relay.py` | 17,511 | `85f56d22014e80f859e519db7baaffc6` | spot_container:/root/ | identical |
| `real_robot/stack/nav2r_ledger.py` | 24,583 | `4efb7a5118054b6ac6aee34c7d74feb4` | spot_container:/root/ | identical |
| `real_robot/stack/nav2r_mppi.yaml` | 7,850 | `cc837c231d596b35fa854d05a53cb960` | spot_container:/root/ | identical |
| `real_robot/stack/real_stop.sh` | 1,414 | `cf822ab6ab31e87dddd1fe86f1028d52` | spot_container:/root/ | identical |
| `real_robot/stack/run_explorer_real.sh` | 1,874 | `6e4ac6601e4411cfe531c75658f1cb9a` | spot_container:/root/ | CHANGED for repo (deployed 44bcbfee) |
| `real_robot/stack/run_map_real.sh` | 5,588 | `9c934e9af6804b9301a0eb6ac1f0157f` | spot_container:/root/ | identical |
| `real_robot/stack/run_nav2_real.sh` | 9,063 | `d130a60d110dd0789daa82f4b3cddb0e` | spot_container:/root/ | identical |
| `real_robot/stack/spot_nvblox_mapping.launch.py` | 34,055 | `0dbd4694b1a376239eda225ad5818d21` | spot_container:/root/ | CHANGED for repo (deployed 2b22fff4) |
| `real_robot/stack/stop_map_real.sh` | 1,321 | `8dab8f87523cc126943feaa79ba5b7f9` | spot_container:/root/ | identical |
| `real_robot/stack/stop_nav2_real.sh` | 4,066 | `01de93e822ee77a08cbabb98b709c1ef` | spot_container:/root/ | identical |
| `stack/config/fastdds_largemsg.xml` | 1,393 | `757cc452b0558d4b2d4779bb15d72dfd` | spot_container:/root/ | identical |
| `stack/config/fastdds_udp_only.xml` | 765 | `f230e26ef15696d86e303fb82105c2d4` | spot_container:/root/ | identical |
| `stack/config/nav_nvblox.rviz` | 3,938 | `6aeba25892cc05b5e4938c1990787c8e` | spot_container:/root/ | identical |
| `stack/config/nav_nvblox_isaac_ab.rviz` | 5,646 | `f6a082211d6f4702123d4402c6d854fc` | spot_container:/root/ | identical |
| `stack/config/nav_nvblox_small.rviz` | 5,646 | `ed666d83729f6448738663d356c43946` | spot_container:/root/ | identical |
| `stack/explorer/nav2x_explore_gate.py` | 8,244 | `38ac9fed2546fcacb1d2c3d4d7179f70` | spot_container:/root/ | identical |
| `stack/explorer/nav2x_explore_isaac.sh` | 6,405 | `a694560b70601a859d48475d746a867f` | spot_container:/root/ | identical |
| `stack/explorer/nav2x_explore_metrics.py` | 9,994 | `e0228dd4877129c9086619d2173cd744` | spot_container:/root/ | identical |
| `stack/explorer/nav2x_explore_report.py` | 5,273 | `3bf128fe334801dd5c3bb0e4cb15c510` | spot_container:/root/ | identical |
| `stack/explorer/nav2x_explore_stop.sh` | 3,329 | `295e8eaf1fdd343ac81254b79a15c7e8` | spot_container:/root/ | identical |
| `stack/explorer/nvblox_explorer.py` | 94,689 | `d0fa3efd28940a37ae8344a7e0cdfcd2` | spot_container:/root/ | identical |
| `stack/explorer/nvblox_explorer_gf.py` | 118,920 | `ec525430e75305f5d3b004a033d4ac14` | spot_container:/root/ | identical |
| `stack/explorer/nvblox_explorer_latchfix.py` | 95,113 | `52e075ea053620eb9af9b2b625148bc6` | spot_container:/root/ | identical |
| `stack/explorer/wgf_validate.py` | 25,941 | `db4135c946bce887ba44de4c7fcc29bc` | spot_container:/root/ | identical |
| `stack/mapper/nvblox_live.py` | 88,230 | `f1e072896b0d151586c2d3540ed96c7b` | spot_container:/root/ | identical |
| `stack/mapper/nvblox_live_v2.py` | 129,120 | `e6478e859bfe86fbdba9eeae017816f5` | spot_container:/root/ | identical |
| `stack/mapper/run_map_sim.sh` | 15,151 | `9d0aa3d9c0ebe6d9bc6f7448048c42fd` | spot_container:/root/ | identical |
| `stack/mapper/run_nvblox_live_robot.sh` | 5,150 | `b5650685439c31086598da0c5080f7cb` | spot_container:/root/ | identical |
| `stack/mapper/run_nvblox_live_robot_v2.sh` | 5,411 | `9e7178dafd13dc2d360c7f4a72a5a8a9` | spot_container:/root/ | identical |
| `stack/mapper/stop_map_sim.sh` | 963 | `0532031a86ed4d2f97d3c5a4d0992a9d` | spot_container:/root/ | identical |
| `stack/nav/cmd_gait_bias.py` | 4,483 | `777a9ec31bba80d7c4f8774badfb3c39` | spot_container:/root/ | identical |
| `stack/nav/nav2r_cap_floor.py` | 5,859 | `76ebf3e8612dfc46239c0d17e50e180b` | spot_container:/root/ | identical |
| `stack/nav/nav2x_click_goal.py` | 2,799 | `4c1feae5ed1752fa09ad7c81908c1e48` | spot_container:/root/ | identical |
| `stack/nav/nav2x_goal_relay2.py` | 24,965 | `a5f2e00d8265aa9d324c71443cdff1a8` | spot_container:/root/ | identical |
| `stack/nav/nav2x_isaac.sh` | 16,544 | `f6360910cbe634579dadd65888928e82` | spot_container:/root/ | identical |
| `stack/nav/nav2x_isaac_mppi.yaml` | 8,392 | `0f96b97005f799938ff16cc1ef062ebf` | spot_container:/root/ | identical |
| `stack/nav/nav2x_stall_escape.py` | 23,067 | `8c66087b553a98372eea45e314f0d428` | spot_container:/root/ | identical |
| `stack/nav/nav2x_stop.sh` | 3,268 | `ccf96cd5a88dbc5035b2889114378076` | spot_container:/root/ | identical |
| `stack/nav/nav_safety.py` | 12,618 | `84d3b2041f059f8950cf625be7aef6d7` | spot_container:/root/ | identical |
| `stack/nav/odom_vel_shim.py` | 3,831 | `985683536685145653be4f280e800580` | spot_container:/root/ | identical |
| `stack/tests/nvblox_explorer.py.with-visitmark` | 72,570 | `d8b68eae29ba7330b8129a979a388fe5` | spot_container:/root/ | identical |
| `stack/tests/nvblox_explorer.py.with-visitmark2` | 78,077 | `9d60c5fdc905c1f4b96f94a2e7ae32b5` | spot_container:/root/ | identical |
| `stack/tests/nvblox_explorer.py.with-visitmark3` | 78,081 | `d5d44204d9e89d27503d831f3f05f4db` | spot_container:/root/ | identical |
| `stack/tests/run_tests.sh` | 1,840 | `57f8d42832dbc3fce33f67bc76fd03bc` | new in repo | new |
| `stack/tests/test_cmspeckfix.py` | 2,795 | `04e5fe7bdd053fe1b89e00c738677ed1` | spot_container:/root/ | identical |
| `stack/tests/test_endgame_latchfix.py` | 8,060 | `1f1f742a8d2da5c0c2b78fea0f2ecadd` | spot_container:/root/ | identical |
| `stack/tests/test_floor_band.py` | 31,293 | `58297e4c1a01310f81d53bf9af8571e7` | spot_container:/root/ | CHANGED for repo (deployed 6c3cc46e) |
| `stack/tests/test_nav2x_explore_gate.py` | 6,125 | `051baa8298919d592cdeba7bab902294` | host-only: handoff/spot/realbot_port/nav2x | identical |
| `stack/tests/test_nav2x_stall_escape.py` | 13,305 | `18294eef066d8c8f1bf641133c754d3e` | host-only: handoff/spot/realbot_port/nav2x | CHANGED for repo (source 1968a931) |
| `stack/tests/test_nvblox_explorer_ast.py` | 20,731 | `c74ef048b611a2205801b520d32e3431` | spot_container:/root/ | identical |
| `stack/tests/test_nvblox_explorer_ast_v2.py` | 25,313 | `ef56c32ed514f35043d05c8c6bcbe114` | spot_container:/root/ | identical |
| `stack/tests/test_nvblox_explorer_ast_v3.py` | 25,641 | `9ec65b97f44237ee3776b39acf3f8f45` | spot_container:/root/ | identical |
| `tools/analyze_ab.py` | 16,964 | `8010c32eb662bb6b3b4024eb936afe6a` | host-only: handoff/spot/realbot_port/nav2x | CHANGED for repo (source 7047c2cc) |
| `tools/compare_runs.py` | 4,897 | `068be54b2305e3328cb679940d6c916e` | host-only: handoff/spot/realbot_port/nav2x/expsmall4v6 | CHANGED for repo (source 36673d63) |
| `tools/crest_map_defect.py` | 3,635 | `4317b5119a465a25daec01309dfccdf8` | host-only: handoff/spot/realbot_port/nav2x | CHANGED for repo (source 65329461) |
| `tools/crest_probe.py` | 17,898 | `2f3854deec04886ce267098c5e7a8db4` | spot_container:/root/ | identical |
| `tools/crest_probe_small.py` | 20,456 | `14d67ba678e9ba6d2f7bb007bf6fd17b` | spot_container:/root/ | identical |
| `tools/digest.py` | 9,590 | `03c15048fdc0df7427d5dfe9d3172721` | spot_container:/root/ | identical |
| `tools/nav2x_cand_place_probe.py` | 9,030 | `3dcaf49a657cbe09b30691c35c63037d` | spot_container:/root/ | identical |
| `tools/nav2x_footprint_watch.py` | 7,140 | `002c5fb833738def2b861a846ec474ce` | spot_container:/root/ | identical |
| `tools/nav2x_goal_place_probe.py` | 6,815 | `df58f32ed174cb46402f0ea90ac905d2` | spot_container:/root/ | identical |
| `training/checkpoints/stage1d_model_4295.pt` | 4,584,373 | `4afd9c296ad42b204cdd5cd60e1194de` | IsaacLab logs/2026-07-26_22-16-14_stage1d/ | identical |
| `training/configs/stage1b/IsaacLab_tracked_diff_at_train_time.txt` | 13,433 | `28f467df85b7f4bc162c0a0d4772244c` | IsaacLab logs/2026-07-25_19-59-08_stage1b/ | identical |
| `training/configs/stage1b/agent.yaml` | 1,031 | `b575feb77f3c2e8c95ce9feba081e135` | IsaacLab logs/2026-07-25_19-59-08_stage1b/ | identical |
| `training/configs/stage1b/env.yaml` | 50,895 | `cab03f41a51d7493e28e96923d4a2640` | IsaacLab logs/2026-07-25_19-59-08_stage1b/ | identical |
| `training/configs/stage1c/IsaacLab_tracked_diff_at_train_time.txt` | 15,600 | `1f35652c8339e77a70128122ed2d56e7` | IsaacLab logs/2026-07-26_11-24-58_stage1c/ | identical |
| `training/configs/stage1c/agent.yaml` | 1,051 | `39abea567520b416c5b190b4fa330b0a` | IsaacLab logs/2026-07-26_11-24-58_stage1c/ | identical |
| `training/configs/stage1c/env.yaml` | 51,100 | `a992f52ffa6750abd6829b6651615f36` | IsaacLab logs/2026-07-26_11-24-58_stage1c/ | identical |
| `training/configs/stage1d/IsaacLab_tracked_diff_at_train_time.txt` | 24,081 | `cadb1a8f59abba72fee4a8fbc74a758d` | IsaacLab logs/2026-07-26_22-16-14_stage1d/ | identical |
| `training/configs/stage1d/agent.yaml` | 1,259 | `43c38fb37c53202ba3b296c36abdf885` | IsaacLab logs/2026-07-26_22-16-14_stage1d/ | identical |
| `training/configs/stage1d/env.yaml` | 52,847 | `473203b43adf605b3df1fd9d88ec74fa` | IsaacLab logs/2026-07-26_22-16-14_stage1d/ | identical |
| `training/isaaclab_v2.3.2_spot_rough.patch` | 67,842 | `3a08c3db47c724522d2621f8d3fa5111` | new in repo | new |
| `training/policies/policy_stage1b.onnx` | 764,693 | `4f8d589ba821c5cb503edbbebb06f8c7` | IsaacLab logs/2026-07-25_19-59-08_stage1b/exported/ | identical |
| `training/policies/policy_stage1b.pt` | 775,442 | `741c3f04f9ad7f883eb3d1b6492ebc73` | IsaacLab logs/2026-07-25_19-59-08_stage1b/exported/ | identical |
| `training/policies/policy_stage1c.onnx` | 764,693 | `702f1de15716fcb36b7680febeecbf8b` | IsaacLab logs/2026-07-26_11-24-58_stage1c/exported/ | identical |
| `training/policies/policy_stage1c.pt` | 775,442 | `9fda28ad9b6063399d84422e70f8be99` | IsaacLab logs/2026-07-26_11-24-58_stage1c/exported/ | identical |
| `training/policies/policy_stage1d.onnx` | 764,693 | `890bd8ca38fe6d8818cc142279a513d9` | IsaacLab logs/2026-07-26_22-16-14_stage1d/exported/ | identical |
| `training/policies/policy_stage1d.pt` | 775,442 | `55687d17055de925efa98109edfa059b` | IsaacLab logs/2026-07-26_22-16-14_stage1d/exported/ | identical |
| `training/scripts/eval_spot_cmd.py` | 21,507 | `6569ef2bce508258b91a649e593fd9e5` | spot_isaac_rl/ | identical |
| `training/scripts/eval_spot_rough.py` | 7,150 | `07c8b97fdc4a392a5b401ea54ca72a57` | spot_isaac_rl/ | identical |
| `training/scripts/make_warmstart.py` | 3,193 | `36a7319d2c6dda01867dd6453f52a536` | spot_isaac_rl/ | identical |
| `training/scripts/run_isaaclab_train.sh` | 2,403 | `be7c183ec9fd8effcc55b16df91094d6` | spot_isaac_rl/ | identical |
| `training/scripts/run_stage1c_evals.sh` | 1,532 | `5cdbd326e68ba67529b60c4fbe844d0b` | spot_isaac_rl/ | identical |
| `training/scripts/run_stage1d_evals.sh` | 2,022 | `49d56737852034bd19c9afa0f5384499` | spot_isaac_rl/ | identical |
| `training/scripts/train_spot_rough.sh` | 2,090 | `eb9a3e8633f87149bf46e8abae53df85` | spot_isaac_rl/ | identical |
