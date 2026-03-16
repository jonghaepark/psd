from gym.envs.registration import register


def register_custom_envs():
    register(
        id="Ant-v3",
        entry_point="envs.mujoco.ant_v3:AntEnv",
        max_episode_steps=300,
        reward_threshold=6000,
    )

    register(
        id="Hopper-v3",
        entry_point="envs.mujoco.hopper_v3:HopperEnv",
        max_episode_steps=400,
        reward_threshold=3800.0,
    )

    register(
        id="Walker2d-v3",
        entry_point="envs.mujoco.walker2d_v3:Walker2dEnv",
        max_episode_steps=600,
    )

    register(
        id="Humanoid-v3",
        entry_point="envs.mujoco.humanoid_v3:HumanoidEnv",
        max_episode_steps=400,
    )

    register(
        id="Halfcheetah-v3",
        entry_point="envs.mujoco.half_cheetah_v3:HalfCheetahEnv",
        max_episode_steps=200,
    )
