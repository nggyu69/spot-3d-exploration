"""
velodyne_record.launch.py --- runs INSIDE the CORE I/O recording container.

Same composed VLP-16 driver+transform as the laptop's velodyne_bridge_composed.launch.py, but listens
on UDP 2370 (NOT 2368 — that port is owned by Boston Dynamics' velodyne_service on the CORE I/O). The
tap-reinject shim (coreio_velodyne_forward.py --udp 127.0.0.1:2370) feeds raw VLP-16 payloads here.
Publishes /velodyne_points in frame spot/velodyne (the rigid mount; do NOT use BD's world-anchored frame).
"""
import os
import yaml
import ament_index_python.packages
from launch import LaunchDescription
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode

REINJECT_PORT = 2370          # BD owns 2368 on the CORE I/O; the tap re-injects raw payloads here


def generate_launch_description():
    driver_share = ament_index_python.packages.get_package_share_directory('velodyne_driver')
    with open(os.path.join(driver_share, 'config', 'VLP16-velodyne_driver_node-params.yaml')) as f:
        driver_params = yaml.safe_load(f)['velodyne_driver_node']['ros__parameters']
    driver_params['device_ip'] = ''            # accept re-injected packets from 127.0.0.1 (any source)
    driver_params['port'] = REINJECT_PORT
    driver_params['frame_id'] = 'spot/velodyne'

    convert_share = ament_index_python.packages.get_package_share_directory('velodyne_pointcloud')
    with open(os.path.join(convert_share, 'config', 'VLP16-velodyne_transform_node-params.yaml')) as f:
        convert_params = yaml.safe_load(f)['velodyne_transform_node']['ros__parameters']
    convert_params['calibration'] = os.path.join(convert_share, 'params', 'VLP16db.yaml')
    convert_params['min_range'] = 0.4
    convert_params['max_range'] = 100.0

    container = ComposableNodeContainer(
        name='velodyne_container', namespace='', package='rclcpp_components',
        executable='component_container_mt',
        composable_node_descriptions=[
            ComposableNode(package='velodyne_driver', plugin='velodyne_driver::VelodyneDriver',
                           name='velodyne_driver_node', parameters=[driver_params],
                           extra_arguments=[{'use_intra_process_comms': True}]),
            ComposableNode(package='velodyne_pointcloud', plugin='velodyne_pointcloud::Transform',
                           name='velodyne_transform_node', parameters=[convert_params],
                           extra_arguments=[{'use_intra_process_comms': True}]),
        ],
        output='screen')
    return LaunchDescription([container])
