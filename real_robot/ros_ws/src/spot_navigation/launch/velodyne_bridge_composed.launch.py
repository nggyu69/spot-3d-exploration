"""
velodyne_bridge_composed.launch.py  --- run INSIDE spot_container.

Same as velodyne_bridge.launch.py but runs the driver + transform as composable
nodes in ONE process with intra-process comms. This removes the inter-process DDS
hop where ~40% of scans were being dropped (driver published /velodyne_packets at
~9.8 Hz but the separate transform process only emitted ~5.8 Hz of clouds).

Consumes raw VLP-16 packets re-injected on 127.0.0.1:2368 -> publishes /velodyne_points.

  ros2 launch /tmp/velodyne_bridge_composed.launch.py
  ros2 topic hz /velodyne_points     # target ~10 Hz, ~26k pts
"""
import os
import yaml

import ament_index_python.packages
from launch import LaunchDescription
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode


def generate_launch_description():
    driver_share = ament_index_python.packages.get_package_share_directory('velodyne_driver')
    with open(os.path.join(driver_share, 'config', 'VLP16-velodyne_driver_node-params.yaml')) as f:
        driver_params = yaml.safe_load(f)['velodyne_driver_node']['ros__parameters']
    driver_params['device_ip'] = ''        # accept re-injected packets from 127.0.0.1 (any source)
    driver_params['port'] = 2368
    # The raw sensor-centered cloud is placed via a static spot/body -> spot/velodyne
    # TF (the rigid mount extracted from BD's point-cloud proto: body->sensor =
    # xyz[-0.2375,0,0.1914] quat[0,0,0.309017,0.951057]). Do NOT use BD's
    # 'sensor_origin_velodyne-point-cloud' frame — that one is WORLD-anchored (drifts).
    driver_params['frame_id'] = 'spot/velodyne'

    convert_share = ament_index_python.packages.get_package_share_directory('velodyne_pointcloud')
    with open(os.path.join(convert_share, 'config', 'VLP16-velodyne_transform_node-params.yaml')) as f:
        convert_params = yaml.safe_load(f)['velodyne_transform_node']['ros__parameters']
    convert_params['calibration'] = os.path.join(convert_share, 'params', 'VLP16db.yaml')
    convert_params['min_range'] = 0.4
    convert_params['max_range'] = 100.0

    container = ComposableNodeContainer(
        name='velodyne_container',
        namespace='',
        package='rclcpp_components',
        executable='component_container_mt',
        composable_node_descriptions=[
            ComposableNode(
                package='velodyne_driver',
                plugin='velodyne_driver::VelodyneDriver',
                name='velodyne_driver_node',
                parameters=[driver_params],
                extra_arguments=[{'use_intra_process_comms': True}]),
            ComposableNode(
                package='velodyne_pointcloud',
                plugin='velodyne_pointcloud::Transform',
                name='velodyne_transform_node',
                parameters=[convert_params],
                extra_arguments=[{'use_intra_process_comms': True}]),
        ],
        output='screen',
    )
    return LaunchDescription([container])
