# 来源与许可

## 项目沿革

CDUT Dog 任务、训练适配、机器人资源和跨仿真工具从 [Zhr-ARM/rcdog_lab 的 DreamWaQ 工程](https://github.com/Zhr-ARM/rcdog_lab/tree/dreamwaq/himloco/dreamwaq) 独立整理，并同步此后在训练工程中的改动。自有部分延续原项目的 [GPL-3.0](LICENSE)。本仓库保留上游版权声明、文件头和各组件的许可证。

训练框架基于 Jungyeon Lee（curieuxjy）的 [go2_dreamwaq 中的 dreamwaq](https://github.com/curieuxjy/go2_dreamwaq/tree/main/dreamwaq)。感谢作者公开独立复现，特别是 CENet 与 PPO 训练流程。原始 [MIT 许可及版权声明](LICENSES/DreamWaQ-MIT.txt) 随仓库提供。算法来自 I Made Aswin Nahrendra、Byeongho Yu 与 Hyun Myung 的 [DreamWaQ 论文](https://arxiv.org/abs/2301.10602)。本仓库由 CDUT Dog 项目维护。

## 随附组件

| 来源 | 用途 | 随附文件 |
| --- | --- | --- |
| [leggedrobotics/legged_gym](https://github.com/leggedrobotics/legged_gym) | 并行环境、任务注册、机器人与地形示例 | [原许可](legged_gym/LICENSE) · [资产说明](legged_gym/licenses/assets/) · [依赖声明](legged_gym/licenses/dependencies/) |
| [leggedrobotics/rsl_rl](https://github.com/leggedrobotics/rsl_rl) | PPO、Actor-Critic 和 rollout 存储 | [原许可](rsl_rl/LICENSE) · [依赖声明](rsl_rl/licenses/dependencies/) |
| [上游机器人资源](https://github.com/curieuxjy/go2_dreamwaq/tree/main/dreamwaq/legged_gym/resources/robots) | A1、Go2、ANYmal 和 Cassie 示例 | 保留原模型的文件头与随附许可。上游未单列 Go2 的资源许可，复用该机型前请核实来源和授权 |

## 外部运行环境

[NVIDIA Isaac Gym](https://developer.nvidia.com/isaac-gym)、[PyTorch](https://pytorch.org/)、[MuJoCo](https://github.com/google-deepmind/mujoco)、[ONNX Runtime](https://github.com/microsoft/onnxruntime)、[Viser](https://github.com/viser-project/viser) 与 [Trimesh](https://github.com/mikedh/trimesh) 由使用者按各项目的安装说明获取。仓库不包含 Isaac Gym 安装包或二进制驱动。

首页三个 GIF 由 CDUT Dog 策略在 MuJoCo 中运行并渲染。楼梯尺寸图根据本项目的场景参数绘制。
