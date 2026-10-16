# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Isaac Sim 5.1's SpotFlatTerrainPolicy + PolicyController + config_loader, vendored verbatim
# for the Isaac Sim 6.1 port of spot_lidar_ros2.py. isaacsim.robot.policy.examples 7.0.0
# (Isaac Sim 6.x) replaced both classes with stubs that raise RuntimeError and moved to
# RobotPolicyRunner, whose observation/action path is not the one the stage-1d policy was
# deployed and validated against. The 5.1 code still runs on 6.1 through the deprecated-but-
# shipped isaacsim.core.api / core.prims / core.utils extensions.
#
# Only change vs 5.1: the asset root the stock spot.usd, spot_policy.pt and spot_env.yaml are
# read from is SPOT_ASSETS_ROOT (default: the 5.1 asset root that the 5.1 driver resolved),
# because get_assets_root_path() on 6.1 points at the 6.1 asset tree.

import fnmatch
import io
import os
import sys
from typing import Dict, List, Optional, Tuple

import carb
import numpy as np
import omni
import torch
import yaml
from isaacsim.core.api.controllers.base_controller import BaseController
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.prims import define_prim, get_prim_at_path
from isaacsim.core.utils.rotations import quat_to_rot_matrix
from isaacsim.core.utils.types import ArticulationAction
from omni.physx import get_physx_simulation_interface

SPOT_ASSETS_ROOT = (
    os.environ.get("SPOT_ASSETS_ROOT", "").strip()
    or "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1"
)


def get_assets_root_path():
    return SPOT_ASSETS_ROOT


# ---- 5.1 isaacsim/robot/policy/examples/controllers/config_loader.py --------------------

def parse_env_config(env_config_path: str = "env.yaml") -> dict:
    """
    Parses the environment configuration file.

    Args:
        env_config_path (str, optional): The path to the environment configuration file. Defaults to "env.yaml".

    Returns:
        dict: The parsed environment configuration data.
    """

    class SafeLoaderIgnoreUnknown(yaml.SafeLoader):
        def ignore_unknown(self, node) -> None:
            return None

        def tuple_constructor(loader, node) -> tuple:
            # The node is expected to be a sequence node
            return tuple(loader.construct_sequence(node))

    SafeLoaderIgnoreUnknown.add_constructor("tag:yaml.org,2002:python/tuple", SafeLoaderIgnoreUnknown.tuple_constructor)
    SafeLoaderIgnoreUnknown.add_constructor(None, SafeLoaderIgnoreUnknown.ignore_unknown)

    file_content = omni.client.read_file(env_config_path)[2]
    file = io.BytesIO(memoryview(file_content).tobytes())
    data = yaml.load(file, Loader=SafeLoaderIgnoreUnknown)
    return data


def get_robot_joint_properties(
    data: dict, joint_names: List[str]
) -> Tuple[List[float], List[float], List[float], List[float], List[float], List[float]]:
    """
    Gets the robot joint properties from the environment configuration data.

    Args:
        data (dict): The environment configuration data.
        joint_names (List[str]): The list of joint names in the expected order.

    Returns:
        tuple: A tuple containing the effort limits, velocity limits, stiffness, damping, default positions, and default velocities.
    """
    actuator_data = data.get("scene").get("robot").get("actuators")
    stiffness = {}
    damping = {}
    effort_limits = {}
    velocity_limits = {}
    default_pos = {}
    default_vel = {}
    joint_names_expr_list = []

    for actuator in actuator_data:
        actuator_config = actuator_data.get(actuator)
        joint_names_expr = actuator_config.get("joint_names_expr")
        joint_names_expr_list.extend(joint_names_expr)

        effort_limit = actuator_config.get("effort_limit")
        velocity_limit = actuator_config.get("velocity_limit")
        joint_stiffness = actuator_config.get("stiffness")
        joint_damping = actuator_config.get("damping")

        if isinstance(effort_limit, (float, int)) or effort_limit is None:
            if effort_limit is None or effort_limit == float("inf"):
                effort_limit = float(sys.maxsize)
            for names in joint_names_expr:
                effort_limits[names] = float(effort_limit)
        elif isinstance(effort_limit, dict):
            effort_limits.update(effort_limit)
        else:
            carb.log_error(f"Failed to parse effort limit, expected float, int, or dict, got: {type(effort_limit)}")

        if isinstance(velocity_limit, (float, int)) or velocity_limit is None:
            if velocity_limit is None or velocity_limit == float("inf"):
                velocity_limit = float(sys.maxsize)
            for names in joint_names_expr:
                velocity_limits[names] = float(velocity_limit)
        elif isinstance(velocity_limit, dict):
            velocity_limits.update(velocity_limit)
        else:
            carb.log_error(f"Failed to parse velocity limit, expected float, int, or dict, got: {type(velocity_limit)}")

        if isinstance(joint_stiffness, (float, int)) or joint_stiffness is None:
            if joint_stiffness is None:
                joint_stiffness = 0
            for names in joint_names_expr:
                stiffness[names] = float(joint_stiffness)
        elif isinstance(joint_stiffness, dict):
            stiffness.update(joint_stiffness)
        else:
            carb.log_error(f"Failed to parse stiffness, expected float, int, or dict, got: {type(joint_stiffness)}")

        if isinstance(joint_damping, (float, int)) or joint_damping is None:
            if joint_damping is None:
                joint_damping = 0
            for names in joint_names_expr:
                damping[names] = float(joint_damping)
        elif isinstance(joint_damping, dict):
            damping.update(joint_damping)
        else:
            carb.log_error(f"Failed to parse damping, expected float, int, or dict, got: {type(joint_damping)}")

    # parse default joint position
    init_joint_pos = data.get("scene").get("robot").get("init_state").get("joint_pos")
    if isinstance(init_joint_pos, (float, int)):
        for names in joint_names_expr:
            default_pos[names] = float(init_joint_pos)
    elif isinstance(init_joint_pos, dict):
        default_pos.update(init_joint_pos)
    else:
        carb.log_error(
            f"Failed to parse init state joint position, expected float, int, or dict, got: {type(init_joint_pos)}"
        )

    # parse default joint velocity
    init_joint_vel = data.get("scene").get("robot").get("init_state").get("joint_vel")
    if isinstance(init_joint_vel, (float, int)):
        for names in joint_names_expr:
            default_vel[names] = float(init_joint_vel)
    elif isinstance(init_joint_vel, dict):
        default_vel.update(init_joint_vel)
    else:
        carb.log_error(
            f"Failed to parse init state vel position, expected float, int, or dict, got: {type(init_joint_vel)}"
        )

    stiffness_inorder = []
    damping_inorder = []
    effort_limits_inorder = []
    velocity_limits_inorder = []
    default_pos_inorder = []
    default_vel_inorder = []

    for joint in joint_names:
        for pattern in joint_names_expr_list:
            if fnmatch.fnmatch(joint, pattern.replace(".", "*") + "*"):
                if pattern in stiffness:
                    stiffness_inorder.append(stiffness[pattern])
                else:
                    stiffness_inorder.append(0)
                    carb.log_warn(f"{joint} stiffness not found, setting to 0")
                if pattern in damping:
                    damping_inorder.append(damping[pattern])
                else:
                    damping_inorder.append(0)
                    carb.log_warn(f"{joint} damping not found, setting to 0")
                if pattern in effort_limits:
                    effort_limits_inorder.append(effort_limits[pattern])
                else:
                    effort_limits_inorder.append(0)
                    carb.log_warn(f"{joint} effort limit not found, setting to 0")
                if pattern in velocity_limits:
                    velocity_limits_inorder.append(velocity_limits[pattern])
                else:
                    velocity_limits_inorder.append(0)
                    carb.log_warn(f"{joint} velocity limit not found, setting to 0")
                break

        default_position_found = False
        for pattern in default_pos:
            if fnmatch.fnmatch(joint, pattern.replace(".", "*") + "*"):
                default_pos_inorder.append(default_pos[pattern])
                default_position_found = True
                break
        if not default_position_found:
            default_pos_inorder.append(0)
            carb.log_warn(f"{joint} default position not found, setting to 0")

        default_velocity_found = False
        for pattern in default_vel:
            if fnmatch.fnmatch(joint, pattern.replace(".", "*") + "*"):
                default_vel_inorder.append(default_vel[pattern])
                default_velocity_found = True
                break
        if not default_velocity_found:
            default_vel_inorder.append(0)
            carb.log_warn(f"{joint} default velocity not found, setting to 0")

    return (
        effort_limits_inorder,
        velocity_limits_inorder,
        stiffness_inorder,
        damping_inorder,
        default_pos_inorder,
        default_vel_inorder,
    )


def get_articulation_props(data: dict) -> dict:
    """
    Gets the articulation properties from the environment configuration data.

    Args:
        data (dict): The environment configuration data.

    Returns:
        dict: The articulation properties.
    """
    return data.get("scene").get("robot").get("spawn").get("articulation_props")


def get_physics_properties(data: dict) -> dict:
    """
    Gets the physics properties from the environment configuration data.

    Args:
        data (dict): The environment configuration data.

    Returns:
        tuple: A tuple containing the decimation, dt, and render interval.
    """
    return data.get("decimation"), data.get("sim").get("dt"), data.get("sim").get("render_interval")


def get_observations(data: dict) -> dict:
    """
    Gets the observations from the environment configuration data.

    Args:
        data (dict): The environment configuration data.

    Returns:
        dict: The observations.
    """
    return data.get("observations").get("policy")


def get_action(data: dict) -> dict:
    """
    Gets the actions from the environment configuration data.

    Args:
        data (dict): The environment configuration data.

    Returns:
        dict: The actions.
    """
    return data.get("actions")


def get_physx_settings(data: dict) -> dict:
    """
    Gets the PhysX settings from the environment configuration data.

    Args:
        data (dict): The environment configuration data.

    Returns:
        dict: The PhysX settings.
    """
    return data.get("sim").get("physx")


# ---- 5.1 isaacsim/robot/policy/examples/controllers/policy_controller.py ----------------

class PolicyController(BaseController):
    """
    A controller that loads and executes a policy from a file.

    Args:
        name (str): The name of the controller.
        prim_path (str): The path to the prim in the stage.
        root_path (Optional[str], None): The path to the articulation root of the robot
        usd_path (Optional[str], optional): The path to the USD file. Defaults to None.
        position (Optional[np.ndarray], optional): The initial position of the robot. Defaults to None.
        orientation (Optional[np.ndarray], optional): The initial orientation of the robot. Defaults to None.

    Attributes:
        robot (SingleArticulation): The robot articulation.
    """

    def __init__(
        self,
        name: str,
        prim_path: str,
        root_path: Optional[str] = None,
        usd_path: Optional[str] = None,
        position: Optional[np.ndarray] = None,
        orientation: Optional[np.ndarray] = None,
    ) -> None:
        prim = get_prim_at_path(prim_path)

        if not prim.IsValid():
            prim = define_prim(prim_path, "Xform")
            if usd_path:
                prim.GetReferences().AddReference(usd_path)
            else:
                carb.log_error("unable to add robot usd, usd_path not provided")

        if root_path == None:
            self.robot = SingleArticulation(prim_path=prim_path, name=name, position=position, orientation=orientation)
        else:
            self.robot = SingleArticulation(prim_path=root_path, name=name, position=position, orientation=orientation)

    def load_policy(self, policy_file_path, policy_env_path) -> None:
        """
        Loads a policy from a file.

        Args:
            policy_file_path (str): The path to the policy file.
            policy_env_path (str): The path to the environment configuration file.
        """
        file_content = omni.client.read_file(policy_file_path)[2]
        file = io.BytesIO(memoryview(file_content).tobytes())
        self.policy = torch.jit.load(file)
        self.policy_env_params = parse_env_config(policy_env_path)

        self._decimation, self._dt, self.render_interval = get_physics_properties(self.policy_env_params)

    def initialize(
        self,
        physics_sim_view: omni.physics.tensors.SimulationView = None,
        effort_modes: str = "force",
        control_mode: str = "position",
        set_gains: bool = True,
        set_limits: bool = True,
        set_articulation_props: bool = True,
    ) -> None:
        """
        Initializes the robot and sets up the controller.

        Args:
            physics_sim_view (optional): The physics simulation view.
            effort_modes (str, optional): The effort modes. Defaults to "force".
            control_mode (str, optional): The control mode. Defaults to "position".
            set_gains (bool, optional): Whether to set the joint gains. Defaults to True.
            set_limits (bool, optional): Whether to set the limits. Defaults to True.
            set_articulation_props (bool, optional): Whether to set the articulation properties. Defaults to True.
        """
        self.robot.initialize(physics_sim_view=physics_sim_view)
        self.robot.get_articulation_controller().set_effort_modes(effort_modes)

        # TODO: Must flush when FSD is enabled.
        # Otherwise the delayed FSD handling next frame will overwrite set_max_efforts below
        get_physx_simulation_interface().flush_changes()

        self.robot.get_articulation_controller().switch_control_mode(control_mode)
        max_effort, max_vel, stiffness, damping, self.default_pos, self.default_vel = get_robot_joint_properties(
            self.policy_env_params, self.robot.dof_names
        )
        if set_gains:
            self.robot._articulation_view.set_gains(stiffness, damping)
        if set_limits:
            self.robot._articulation_view.set_max_efforts(max_effort)

            # TODO: Must flush when FSD is enabled.
            # Otherwise the delayed FSD handling next frame will overwrite set_max_efforts below
            get_physx_simulation_interface().flush_changes()

            self.robot._articulation_view.set_max_joint_velocities(max_vel)
        if set_articulation_props:
            self._set_articulation_props()

    def _set_articulation_props(self) -> None:
        """
        Sets the articulation root properties from the policy environment parameters.
        """
        articulation_prop = get_articulation_props(self.policy_env_params)

        solver_position_iteration_count = articulation_prop.get("solver_position_iteration_count")
        solver_velocity_iteration_count = articulation_prop.get("solver_velocity_iteration_count")
        stabilization_threshold = articulation_prop.get("stabilization_threshold")
        enabled_self_collisions = articulation_prop.get("enabled_self_collisions")
        sleep_threshold = articulation_prop.get("sleep_threshold")

        if solver_position_iteration_count not in [None, float("inf")]:
            self.robot.set_solver_position_iteration_count(solver_position_iteration_count)
        if solver_velocity_iteration_count not in [None, float("inf")]:
            self.robot.set_solver_velocity_iteration_count(solver_velocity_iteration_count)
        if stabilization_threshold not in [None, float("inf")]:
            self.robot.set_stabilization_threshold(stabilization_threshold)
        if isinstance(enabled_self_collisions, bool):
            self.robot.set_enabled_self_collisions(enabled_self_collisions)
        if sleep_threshold not in [None, float("inf")]:
            self.robot.set_sleep_threshold(sleep_threshold)

    def _compute_action(self, obs: np.ndarray) -> np.ndarray:
        """
        Computes the action from the observation using the loaded policy.

        Args:
            obs (np.ndarray): The observation.

        Returns:
            np.ndarray: The action.
        """
        with torch.no_grad():
            obs = torch.from_numpy(obs).view(1, -1).float()
            action = self.policy(obs).detach().view(-1).numpy()
        return action

    def _compute_observation(self) -> NotImplementedError:
        """
        Computes the observation. Not implemented.
        """

        raise NotImplementedError(
            "Compute observation need to be implemented, expects np.ndarray in the structure specified by env yaml"
        )

    def forward(self) -> NotImplementedError:
        """
        Forwards the controller. Not implemented.
        """
        raise NotImplementedError(
            "Forward needs to be implemented to compute and apply robot control from observations"
        )

    def post_reset(self) -> None:
        """
        Called after the controller is reset.
        """
        self.robot.post_reset()


# ---- 5.1 isaacsim/robot/policy/examples/robots/spot.py -----------------------------------

class SpotFlatTerrainPolicy(PolicyController):
    """The Spot quadruped"""

    def __init__(
        self,
        prim_path: str,
        root_path: Optional[str] = None,
        name: str = "spot",
        usd_path: Optional[str] = None,
        position: Optional[np.ndarray] = None,
        orientation: Optional[np.ndarray] = None,
    ) -> None:
        """
        Initialize robot and load RL policy.

        Args:
            prim_path (str) -- prim path of the robot on the stage
            root_path (Optional[str]): The path to the articulation root of the robot
            name (str) -- name of the quadruped
            usd_path (str) -- robot usd filepath in the directory
            position (np.ndarray) -- position of the robot
            orientation (np.ndarray) -- orientation of the robot

        """
        assets_root_path = get_assets_root_path()
        if usd_path == None:
            usd_path = assets_root_path + "/Isaac/Robots/BostonDynamics/spot/spot.usd"

        super().__init__(name, prim_path, root_path, usd_path, position, orientation)

        self.load_policy(
            assets_root_path + "/Isaac/Samples/Policies/Spot_Policies/spot_policy.pt",
            assets_root_path + "/Isaac/Samples/Policies/Spot_Policies/spot_env.yaml",
        )
        self._action_scale = 0.2
        self._previous_action = np.zeros(12)
        self._policy_counter = 0

    def _compute_observation(self, command):
        """
        Compute the observation vector for the policy

        Argument:
        command (np.ndarray) -- the robot command (v_x, v_y, w_z)

        Returns:
        np.ndarray -- The observation vector.

        """
        lin_vel_I = self.robot.get_linear_velocity()
        ang_vel_I = self.robot.get_angular_velocity()
        pos_IB, q_IB = self.robot.get_world_pose()

        R_IB = quat_to_rot_matrix(q_IB)
        R_BI = R_IB.transpose()
        lin_vel_b = np.matmul(R_BI, lin_vel_I)
        ang_vel_b = np.matmul(R_BI, ang_vel_I)
        gravity_b = np.matmul(R_BI, np.array([0.0, 0.0, -1.0]))

        obs = np.zeros(48)
        # Base lin vel
        obs[:3] = lin_vel_b
        # Base ang vel
        obs[3:6] = ang_vel_b
        # Gravity
        obs[6:9] = gravity_b
        # Command
        obs[9:12] = command
        # Joint states
        current_joint_pos = self.robot.get_joint_positions()
        current_joint_vel = self.robot.get_joint_velocities()
        obs[12:24] = current_joint_pos - self.default_pos
        obs[24:36] = current_joint_vel
        # Previous Action
        obs[36:48] = self._previous_action

        return obs

    def forward(self, dt, command):
        """
        Compute the desired torques and apply them to the articulation

        Argument:
        dt (float) -- Timestep update in the world.
        command (np.ndarray) -- the robot command (v_x, v_y, w_z)

        """
        if self._policy_counter % self._decimation == 0:
            obs = self._compute_observation(command)
            self.action = self._compute_action(obs)
            self._previous_action = self.action.copy()

        action = ArticulationAction(joint_positions=self.default_pos + (self.action * self._action_scale))
        self.robot.apply_action(action)

        self._policy_counter += 1
