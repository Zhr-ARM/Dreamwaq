from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


class CdutDogCfg(LeggedRobotCfg):
    """DreamWaQ configuration for CDUT Dog (rcdog_lab URDF).
    Inherits directly from LeggedRobotCfg; DreamWaQ/terrain/reward/DR params
    reference A1RoughWaqCfg, while standing pose and joint PD reference rcdog_lab.
    """

    class terrain(LeggedRobotCfg.terrain):
        measure_heights = True
        # terrain types: [smooth slope, rough slope, stairs up, stairs down, discrete]
        terrain_proportions = [0.1, 0.1, 0.35, 0.25, 0.2]

        # Uniform dimensions per tile. Going is the distance between successive noses.
        randomize_stairs = True
        stair_seed = 1
        stair_random_start_level = 6
        # Rise, going, overhang (inclusive mm ranges), fraction with overhang.
        stair_levels_mm = [
            [[80, 95],   [280, 350], [0, 0],   0.00],
            [[105, 120], [260, 350], [10, 15], 0.25],
            [[130, 145], [250, 330], [10, 20], 0.40],
            [[145, 160], [250, 320], [10, 30], 0.50],
        ]
        stair_thickness_mm = [20, 40]
        stair_target_mm = [148, 283, 20, 30]  # top level also gets a flush version
        stair_short_limit_mm = [250, 150]  # maximum rise at the shortest going
        stair_min_platform = 2.60  # m, unobstructed central spawn area

    class env(LeggedRobotCfg.env):
        num_envs = 4096
        num_observations = 45  # o(45)
        len_obs_history = 5  # o_H
        num_context = 16  # z
        num_estvel = 3  # v
        num_privileged_obs = 190  # d(3) + h(187)
        num_actions = 12
        env_spacing = 3.0  # not used with heightfields/trimeshes
        send_timeouts = True
        episode_length_s = 20

    class init_state(LeggedRobotCfg.init_state):
        # Standing height & default joint angles from Zhr-ARM/rcdog_lab (rcdog.py)
        pos = [0.0, 0.0, 0.37]  # x,y,z [m]
        default_joint_angles = {  # = target angles [rad] when action = 0.0
            "fl_hip_joint": 0.0,
            "fr_hip_joint": 0.0,
            "rl_hip_joint": 0.0,
            "rr_hip_joint": 0.0,
            "fl_thigh_joint": -2.11744715,
            "fr_thigh_joint": -2.11744715,
            "rl_thigh_joint": -2.11744715,
            "rr_thigh_joint": -2.11744715,
            "fl_calf_joint": 1.45661824,
            "fr_calf_joint": 1.45661824,
            "rl_calf_joint": 1.45661824,
            "rr_calf_joint": 1.45661824,
        }

    class control(LeggedRobotCfg.control):
        # PD Drive parameters from Zhr-ARM/rcdog_lab (rcdog.py)
        control_type = "P"
        quantize_j60_pd = True  # Encode nominal joint gains before motor randomization.
        stiffness = {
            "hip_joint": 30.0,
            "thigh_joint": 30.0,
            "calf_joint": 30.0,
        }  # [N*m/rad]
        damping = {
            "hip_joint": 1.0,
            "thigh_joint": 1.0,
            "calf_joint": 1.0,
        }  # [N*m*s/rad]
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = {
            "hip_joint": 0.125,
            "thigh_joint": 0.25,
            "calf_joint": 0.25,
        }
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4  # 50Hz @ 200Hz sim

    class sim(LeggedRobotCfg.sim):
        dt = 0.005  # 200Hz
        substeps = 1
        gravity = [0.0, 0.0, -9.81]  # [m/s^2]
        up_axis = 1  # 0 is y, 1 is z

    class asset(LeggedRobotCfg.asset):
        file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/cdut_dog/urdf/cdut_dog_mid360.urdf"
        name = "cdut_dog"
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = ["base"]
        self_collisions = 1  # 1 to disable, 0 to enable
        flip_visual_attachments = False  # STL meshes
        armature = {
            "hip_joint": 0.0015,
            "thigh_joint": 0.0015,
            "calf_joint": 0.016,
        }

    class commands(LeggedRobotCfg.commands):
        inference_policy = False
        inference_command = "x"  # "y", "mix"
        curriculum = True
        max_curriculum = 1.0
        num_commands = 4  # lin_vel_x, lin_vel_y, ang_vel_yaw, heading
        resampling_time = 10.0  # [s]
        heading_command = True  # Compute yaw rate from heading error.
        stair_straight_prob = 0.5  # Per episode starting on up or down stairs.
        stair_vx_range = (0.4, 1.0)  # m/s
        lin_vel_deadzone = 0.1  # [m/s] deadzone for command zeroing & stand_still
        ang_vel_deadzone = 0.1  # [rad/s] deadzone for stand_still yaw check

        class ranges(LeggedRobotCfg.commands.ranges):
            lin_vel_x = [-1.0, 1.0]  # [m/s]
            lin_vel_y = [-1.0, 1.0]  # [m/s]
            ang_vel_yaw = [-1, 1]  # [rad/s]
            heading = [-3.14, 3.14]

    class domain_rand(LeggedRobotCfg.domain_rand):
        system_delay = True
        # Legacy observation interpolation until 2k, full sensor/actuator model at 6k.
        delay_ramp_iterations = [2000, 6000]
        gyro_lpf_hz = 30.0
        # [minimum, maximum, per-policy-tick jitter amplitude] in milliseconds.
        # Gyro transport excludes the low-pass filter, which runs at the physics rate.
        gyro_delay_ms = [2.0, 8.0, 0.5]
        gravity_delay_ms = [3.0, 12.0, 0.5]
        joint_delay_ms = [1.0, 5.0, 0.5]
        action_delay_ms = [1.0, 5.0, 1.0]
        push_robots = True
        push_interval_s = 1.0
        max_push_vel_xy = 1.0
        randomize_friction = True
        friction_range = [0.2, 1.25]
        randomize_base_mass = True
        added_mass_range = [-1.0, 2.0]
        randomize_p_gains = True
        p_gains_range = [0.9, 1.1]
        randomize_d_gains = True
        d_gains_range = [0.9, 1.1]
        randomize_motor_strength = True
        motor_strength_range = [0.9, 1.1]
        randomize_com = True
        com_range = [-0.05, 0.05]

    class rewards(LeggedRobotCfg.rewards):
        """DreamWaQ paper reward weights (referencing A1RoughWaqCfg),
        with base_height_target matched to rcdog_lab standing height (0.33 m).
        """

        only_positive_rewards = False
        soft_dof_pos_limit = 0.9
        base_height_target = 0.33
        desired_foot_height = 0.12

        class scales(LeggedRobotCfg.rewards.scales):
            tracking_lin_vel = 1.0
            tracking_ang_vel = 0.7
            stair_heading = -0.3
            stair_lateral = -0.1  # Ignore the first 5 cm, cap at 50 cm.
            lin_vel_z = -2.0
            ang_vel_xy = -0.05
            orientation = -0.2
            dof_acc = -2.5e-7
            joint_power = -2.0e-5
            base_height = -3.0
            action_rate = -0.01
            smoothness = -0.01
            power_distribution = -1.0e-6
            foot_clearance = -0.01
            hip_pos = -0.5
            termination = -0.0
            torques = -0.0
            dof_vel = -0.0
            feet_air_time = 0.0
            collision = -0.1
            stumble = -0.1
            stand_still = -0.25
            dof_pos_limits = -0.0

    class normalization(LeggedRobotCfg.normalization):
        fixed_norm = False

    class noise(LeggedRobotCfg.noise):
        add_noise = True
        noise_level = 1.0


class CdutDogCfgPPO(LeggedRobotCfgPPO):
    """DreamWaQ PPO + CENet configuration for CDUT Dog.
    Inherits directly from LeggedRobotCfgPPO; parameters reference A1RoughCfgWaqPPO.
    """

    seed = 1

    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01

    class vae:
        beta = 1.0
        beta_limit = 4.0
        learning_rate = 0.01
        min_lr = 0.0015
        patience = 100
        factor = 0.8

    class runner(LeggedRobotCfgPPO.runner):
        obs_rms = True
        privileged_obs_rms = True
        true_vel_rms = True
        ada_boot = True
        boot_anneal_start = 4000
        boot_anneal_end = 8000
        vae_class_name = "CENet"
        run_name = ""
        experiment_name = "cdut_dog"
        max_iterations = 10000
        save_interval = 200
