cmake_minimum_required(VERSION 3.8)
project(spot_navigation)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS
    scripts/tf_freshener.py
    scripts/pointcloud_merger.py
    scripts/cloud_assembler.py
    scripts/cuvslam_odometry.py
    scripts/fastlio_to_tf.py
    scripts/kiss_cloud_prep.py
    scripts/graphnav_odometry.py
    scripts/graphnav_map_publisher.py
    scripts/nvblox_explorer.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
