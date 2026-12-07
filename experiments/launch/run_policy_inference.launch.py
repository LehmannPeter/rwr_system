from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import os
from ament_index_python.packages import get_package_share_directory

# Run an imitation learning policy with the camera and robot feedback streams
# that match the training data.
#
# ros2 launch experiments run_policy_inference.launch.py policy_ckpt_path:=/path/to/policy.ckpt
#
# Teleop recovery mode (APE, since 2026-11-30): recovery_dataset:=<session> also starts what a recording needs, from
# record_demonstration.launch.py without its cameras, hand controller and keyboard runner (this launch has them):
# the Rokoko ingress, the retargeter (disabled at start), the arm teleop node (paused) and the logger, writing to
# <storage_base_path>/<session>/. Nothing of it moves the robot until APE resumes teleop for a take-over; the
# retargeter and the teleop node publish nothing while disabled / paused, so the policy alone commands the robot.
# log_images:=false keeps the camera images out of the inference node's log (recovery mode sets it).
#
# Colour switch: add red_policy_ckpt_path:=/path/to/red_policy.pth to load a second policy, run by the command
# "start red" (APE sends it when the workspace camera shows a red cube; see ape_ui/colour_switch.py).
# blue_policy_ckpt_path:= and yellow_policy_ckpt_path:= do the same for a blue and a yellow cube ("start blue",
# "start yellow"); any of the three may be left out.

def launch_setup(context, *args, **kwargs):
    # Get the launch arguments
    policy_ckpt_path = LaunchConfiguration('policy_ckpt_path')

    # The inference config carries camera_topics/camera_names and the
    # observation/action <-> ros topic mapping (single- or dual-arm).
    inference_cfg_file = LaunchConfiguration('inference_cfg_file').perform(context)
    if inference_cfg_file == '':
        inference_cfg_file = os.path.join(
            get_package_share_directory("experiments"),
            "cfgs",
            "inference_config_cube_sorting.yaml",
        )

    policy_node = Node(
        package='experiments',
        executable='model_inference_node.py',
        name="model_inference",
        output='screen',
        parameters=[{
            "policy_ckpt_path": policy_ckpt_path,
            "red_policy_ckpt_path": ParameterValue(LaunchConfiguration("red_policy_ckpt_path"), value_type=str),
            "blue_policy_ckpt_path": ParameterValue(LaunchConfiguration("blue_policy_ckpt_path"), value_type=str),
            "yellow_policy_ckpt_path": ParameterValue(LaunchConfiguration("yellow_policy_ckpt_path"), value_type=str),
            "inference_cfg_file": inference_cfg_file,
            "logfile_root": "inference_logs",
            "preview": LaunchConfiguration("preview").perform(context) == "true",
            "allow_arm_init": LaunchConfiguration("allow_arm_init").perform(context) == "true",
            "arm_init_pose": ParameterValue(LaunchConfiguration("arm_init_pose"), value_type=str),
            "log_images": LaunchConfiguration("log_images").perform(context) == "true",
         }]
    )

    nodes = []
    oakd_config = LaunchConfiguration("oakd_config").perform(context)
    if oakd_config not in ("", "none"):
        nodes.append(Node(
            package="ingress",
            executable="oakd_node.py",
            name="oakd_node",
            output="screen",
            parameters=[{"config_file": oakd_config}],
        ))

    if LaunchConfiguration("enable_hand_controller").perform(context) == "true":
        nodes.append(Node(
            package="hand_control",
            executable="hand_control_node.py",
            name="hand_controller_node",
            namespace="right",
            output="screen",
            parameters=[{
                "hand_controller/hand_name": "orca_v2",
                "hand_controller/hand_chirality": "right",
                "hand_controller/hand_cfg_name": "orcahand_v2",
                "hand_controller/calibrate": False,
            }],
        ))

    recovery_dataset = LaunchConfiguration("recovery_dataset").perform(context)
    if recovery_dataset:
        nodes.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory("experiments"), "launch", "record_demonstration.launch.py")),
            launch_arguments={
                "oakd_config": "",                    # the cameras run in this launch already
                "enable_hand_controller": "false",    # so does the hand controller
                "enable_keyboard_runner": "false",    # APE drives the services
                "dataset_name": recovery_dataset,
                "storage_base_path": LaunchConfiguration("storage_base_path").perform(context),
                "live_archive": LaunchConfiguration("live_archive").perform(context),
            }.items(),
        ))

    return [*nodes, policy_node]

def generate_launch_description():
    # Declare launch arguments with default values
    policy_ckpt_arg = DeclareLaunchArgument(
        'policy_ckpt_path',
        default_value='',
        description='The ckpt path of the model to load. There should be `config.yaml` in its directory or parent directory'
    )

    red_policy_ckpt_arg = DeclareLaunchArgument(
        'red_policy_ckpt_path',
        default_value='',
        description='Colour switch: a second policy, run instead by the command "start red". Empty: none.'
    )

    blue_policy_ckpt_arg = DeclareLaunchArgument(
        'blue_policy_ckpt_path',
        default_value='',
        description='Colour switch: a policy for a blue cube, run instead by the command "start blue". Empty: none.'
    )

    yellow_policy_ckpt_arg = DeclareLaunchArgument(
        'yellow_policy_ckpt_path',
        default_value='',
        description='Colour switch: a policy for a yellow cube, run instead by the command "start yellow". Empty: none.'
    )

    inference_cfg_arg = DeclareLaunchArgument(
        'inference_cfg_file',
        default_value='',
        description='Inference config path. Empty uses the RWR26 cube sorting config.'
    )

    oakd_config_arg = DeclareLaunchArgument(
        "oakd_config",
        default_value=os.path.join(
            get_package_share_directory("experiments"), "cfgs", "cams", "cube_sorting_task.yaml"
        ),
        description="OAK-D camera config path. Set to 'none' if the cameras are already running.",
    )

    enable_hand_controller_arg = DeclareLaunchArgument(
        "enable_hand_controller",
        default_value="true",
        choices=["true", "false"],
        description="Start the right ORCA v2 controller. The hand moves to neutral on startup.",
    )

    preview_arg = DeclareLaunchArgument(
        "preview",
        default_value="false",
        choices=["true", "false"],
        description="Keep policy outputs on /policy_inference only. The ORCA driver still initializes.",
    )
    allow_arm_init_arg = DeclareLaunchArgument(
        "allow_arm_init",
        default_value="false",
        choices=["true", "false"],
        description="Accept an explicit init_arm command in live mode.",
    )
    arm_init_pose_arg = DeclareLaunchArgument(
        "arm_init_pose",
        default_value="",
        description="Operator-confirmed [x, y, z, qx, qy, qz, qw] in the configured arm command frame.",
    )

    recovery_dataset_arg = DeclareLaunchArgument(
        "recovery_dataset",
        default_value="",
        description="Teleop recovery mode: session name for the recovery demos. Also starts the Rokoko ingress, retargeter, "
                    "arm teleop node and logger (record_demonstration.launch.py without cameras and hand controller).",
    )
    storage_base_path_arg = DeclareLaunchArgument(
        "storage_base_path",
        default_value="tmp",
        description="Recovery mode: folder that holds the session folders (APE: <data>/raw).",
    )
    log_images_arg = DeclareLaunchArgument(
        "log_images",
        default_value="true",
        choices=["true", "false"],
        description="false: the inference node's log keeps actions and states but not the camera images.",
    )

    live_archive_arg = DeclareLaunchArgument(
        "live_archive",
        default_value="false",
        choices=["true", "false"],
        description="Recovery mode: the logger encodes the cameras into the video archive while recording (no raw .h5).",
    )

    # Return the LaunchDescription with all the launch arguments and nodes
    return LaunchDescription([
        recovery_dataset_arg,
        live_archive_arg,
        storage_base_path_arg,
        log_images_arg,
        policy_ckpt_arg,
        red_policy_ckpt_arg,
        blue_policy_ckpt_arg,
        yellow_policy_ckpt_arg,
        inference_cfg_arg,
        oakd_config_arg,
        enable_hand_controller_arg,
        preview_arg,
        allow_arm_init_arg,
        arm_init_pose_arg,
        OpaqueFunction(function=launch_setup)
    ])
