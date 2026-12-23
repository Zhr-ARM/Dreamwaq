# DreamWaQ · CDUT Dog

**用 IMU、关节反馈和短时历史训练四足机器人，在 MuJoCo 里验证同一份行走策略。**

[快速开始](#快速开始) · [训练思路](#训练思路) · [接入自己的机器人](#接入自己的机器人) · [MuJoCo 与 Viser](legged_gym/legged_gym/sim2sim/README.md) · [致谢](#致谢与引用)

| 平地行走 | 上楼 | 下楼 |
| :---: | :---: | :---: |
| ![CDUT Dog 在 MuJoCo 中平地行走](docs/images/flat.gif) | ![CDUT Dog 在 MuJoCo 中走上外挑楼梯](docs/images/ascent.gif) | ![CDUT Dog 在 MuJoCo 中走下外挑楼梯](docs/images/descent.gif) |

三个片段均由 MuJoCo 渲染，使用 `Dec18_13-07-01_iter10000` 策略。机器人静站 2 秒后，给定前进指令 1.0 m/s，横移和偏航角速度指令均为零，开启 J60 模拟。上、下楼截自同一次连续运行，台阶高 148 mm、进深 283 mm、外挑 20 mm、前沿厚 30 mm。

本次仿真走完上、下各 10 级，到达 `x = 8.61 m` 时向右偏了约 0.66 m。跟随镜头容易掩盖偏移，评估时建议同时看世界坐标、航向和停稳情况。单次仿真无法给出实机通过率。

## 为什么选 DreamWaQ

四足机器人踩到台阶时，关节速度、机身角速度和动作响应会一起变化。DreamWaQ 用一段连续观测估计机身速度，并学习反映接触和运动状态的隐变量。策略据此调整下一拍的关节目标。

- **减少感知依赖。** 策略推理只需本体传感器、运动指令和上一拍动作，无需外部里程计、深度图或地形高度图。示例机体包含 MID360 的质量、惯量和几何，策略不读取点云。
- **利用仿真里可以直接测到的量。** 训练时用真实速度监督估计器，Critic 还可以看到地形等额外信息。部署只导出估计器的编码器、归一化参数和 Actor。
- **在换仿真器后检查控制细节。** 用同一份 ONNX 和 JSON 分别跑理想控制与带滤波、延迟、限位的 MuJoCo 仿真，先排查观测和执行器映射，再判断是否需要重新训练。

这种策略依靠接触后的反馈适应地面。面对远处的缺口、悬空落脚点或必须提前绕行的障碍，仍需要额外感知和规划。

本项目基于 [Jungyeon Lee 的 DreamWaQ 独立复现](https://github.com/curieuxjy/go2_dreamwaq/tree/main/dreamwaq)，增加了 CDUT Dog 机体、外挑楼梯课程、直行和偏移奖励、传感器与电机建模、ONNX 导出和 Viser 交互验证。这里发布训练与跨仿真源码，**不附带预训练权重**。实机 ROS 2 工程见 [rcdog_lab](https://github.com/Zhr-ARM/rcdog_lab/tree/dreamwaq/himloco/rc_dog2027)。

## 快速开始

下列命令从仓库根目录运行。先用 Linux 和支持 CUDA 的 NVIDIA GPU 训练，在训练环境导出模型。MuJoCo 与 Viser 使用独立的 CPU 环境，也可以在另一台电脑运行。

### 1. 安装训练环境

参考组合为 Python 3.8、[Isaac Gym Preview 4](https://developer.nvidia.com/isaac-gym)、PyTorch 2.4.1 和 NumPy 1.23.5。请自行获取 Isaac Gym，确认解压目录下存在 `python/setup.py`。下面以 CUDA 12.1 的 PyTorch wheel 为例，按本机驱动选择匹配的构建。

```bash
git clone https://github.com/Zhr-ARM/Dreamwaq.git
cd Dreamwaq
conda create -n dreamwaq python=3.8 -y
conda activate dreamwaq
export ISAAC_GYM_DIR=/path/to/isaacgym

python -m pip install "pip<25.1" "setuptools==59.5.0" wheel
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e "$ISAAC_GYM_DIR/python"
python -m pip install -r requirements.txt
python -m pip install -e ./rsl_rl
python -m pip install -e ./legged_gym
python -c "import isaacgym, torch, rsl_rl, legged_gym; print(torch.cuda.is_available(), rsl_rl.__file__, legged_gym.__file__)"
```

将 `ISAAC_GYM_DIR` 替换为本机路径。最后一行应显示 `True` 和本仓库内两个包的路径。若找不到 `libpython3.8.so.1.0`，在当前终端执行 `export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"`。首次编译 Isaac Gym 扩展需要可用的 C++ 编译工具链。

### 2. 检查环境并训练

```bash
# 先检查环境初始化和两轮更新
python legged_gym/legged_gym/scripts/train.py --task cdut_dog --headless \
  --num_envs 64 --max_iterations 2

# 从随机权重正式训练，默认 4096 个并行环境，10000 轮
python legged_gym/legged_gym/scripts/train.py --task cdut_dog --headless
```

显存紧张时先降低 `--num_envs`。默认关闭 W&B。另开终端进入仓库并激活训练环境，执行 `tensorboard --logdir legged_gym/logs/cdut_dog --port 6006`，打开 [TensorBoard](http://127.0.0.1:6006)。同一个训练目录下保留 `env_cfg.yaml`、`train_cfg.yaml` 和 `model_*.pt`，导出时会一起读取。

### 3. 回放或续训

下文的 `RUN` 是目录名示例，请换成自己训练生成的目录，保留结尾下划线。`STEP` 对应已经保存的检查点编号。

```bash
RUN=Dec18_13-07-01_
STEP=10000
python legged_gym/legged_gym/scripts/play.py --task cdut_dog \
  --load_run "$RUN" --checkpoint "$STEP" --num_envs 16
```

回放需要图形桌面。默认使用估计速度，关闭录像。若要启用录像，先在训练环境安装 `opencv-python-headless<4.12`，再将脚本末尾的 `RECORD_FRAMES` 改为 `True`。回放脚本缩小地形网格并关闭多项随机化和系统延迟，针对具体台阶尺寸的验证见下一节。

需要继续优化时，在训练环境单独执行下面的命令。`--max_iterations 1000` 表示追加 1000 轮。

```bash
python legged_gym/legged_gym/scripts/train.py --task cdut_dog --headless \
  --resume --load_run "$RUN" --checkpoint "$STEP" --max_iterations 1000
```

续训会加载策略、CENet 和优化器。当前实现会重新建立部分归一化统计和环境状态，部分中间检查点记录的内部轮数也可能落后于文件名。续训后请检查实际轮数、延迟课程和估计速度使用比例。

### 4. 导出并查看策略

仅加载自己生成或来源可信的检查点和 YAML。导出过程需要反序列化训练对象。在训练环境中运行下面的命令。

```bash
SIM=legged_gym/legged_gym/sim2sim
python "$SIM/exporters/export_dreamwaq.py" \
  --checkpoint "legged_gym/logs/cdut_dog/$RUN/model_$STEP.pt" \
  --out_dir "$SIM/exported_models/cdut"
```

导出器比较 PyTorch 与 ONNX 的输出。请始终将 `policy.onnx` 和 `policy_config.json` 成对使用。切换到单独环境运行仿真。

```bash
conda create -n dreamwaq-sim python=3.10 -y
conda activate dreamwaq-sim
SIM=legged_gym/legged_gym/sim2sim
python -m pip install -r "$SIM/requirements.txt"
python "$SIM/sim2sim_viser.py" --model "$SIM/exported_models/cdut" \
  --scene flat --headless_steps 150 --cmd_vx 0
python "$SIM/sim2sim_viser.py" --model "$SIM/exported_models/cdut" \
  --scene stairs_nosing --stair_mm 148 283 20 30 --host 127.0.0.1 --port 8080
```

打开 [Viser](http://127.0.0.1:8080)，在侧栏切换模型和场景。先检查静站，再从平地低速前进开始。复现上方指令时重置场景，静站 2 秒后点「快走」。远程转发、8 个场景和 `--ideal` 对照方法见 [Sim2Sim 指南](legged_gym/legged_gym/sim2sim/README.md)。

## 训练思路

### 短时历史如何变成关节目标

```mermaid
flowchart LR
    O["角速度 · 投影重力 · 速度指令<br/>关节位置与速度 · 上一拍动作"] --> H["历史 5 × 45"]
    H --> E["CENet 编码器"]
    E --> V["3 维估计速度"]
    E --> Z["16 维隐变量"]
    O --> A["Actor · 64 维输入"]
    V --> A
    Z --> A
    A --> Q["12 维动作 → 关节目标 → PD"]
    Q --> R["机器人"]
    R --> O
    P["训练时的仿真真值与地形信息"] -.-> C["Critic"]
    C -. "PPO 更新" .-> A
    P -. "速度监督" .-> E
```

[CDUT Dog](legged_gym/legged_gym/envs/cdut_dog/cdut_dog_config.py) 的物理步长为 5 ms，每 4 步执行一次策略。5 帧按从旧到新排列，每帧间隔 20 ms，最早与最新观测相隔 80 ms。每次推理输入 225 个数，输出 12 个关节动作和辅助速度估计。

[CENet](rsl_rl/rsl_rl/vae/cenet.py) 同时学习估计速度、重建下一帧观测并约束隐变量分布。[Actor 与 Critic](rsl_rl/rsl_rl/modules/actor_critic.py) 分别负责选动作和估计状态价值。训练时 Critic 使用 238 维输入，含当前观测、速度和 190 维特权信息。导出的 Actor 将当前 45 维观测、3 维估计速度和 16 维上下文拼接。ONNX 使用上下文均值，包含本任务的观测归一化，外部无需重复归一化。

### 两条并行的训练进度

| 迭代区间 | [传感器和执行延迟](legged_gym/legged_gym/envs/cdut_dog/control_delay.py) | [Actor 的速度来源](rsl_rl/rsl_rl/runners/on_policy_runner.py) |
| --- | --- | --- |
| 0–1999 | 保留初期观测处理，新增延迟模型强度为零 | 依据自适应概率混用仿真速度和估计速度 |
| 2000–3999 | 逐步加入低通滤波、传感器延迟和动作滞后 | 继续自适应采样 |
| 4000–5999 | 延迟强度继续增加 | 估计速度使用概率的下限从 0 线性增至约 50% |
| 6000–7999 | 启用完整延迟模型 | 下限从 50% 增至 100% |
| 8000–9999 | 保持完整模型 | Actor 全部使用估计速度，真实速度仍用于训练监督 |

这样做是为了让策略先学会站稳和跟踪速度，再逐渐适应不同步的反馈。两条进度相互独立。若缩短总训练轮数，记得一起检查 `delay_ramp_iterations` 和 `boot_anneal_start/end`。地形难度还会依据各环境的行走表现单独升降。

### 从速度跟踪到楼梯直行

基础奖励鼓励跟踪线速度和偏航角速度，约束姿态、机身高度、关节加速度和动作突变。接近零指令时，站立项约束关节偏离默认姿态的幅度。换机器人时先确认站立角度、机身高度和可用关节力矩，再调奖励。

[地形生成器](legged_gym/legged_gym/utils/terrain.py) 的配置占比为平滑坡 10%、粗糙坡 10%、上楼 35%、下楼 25%、离散障碍 20%。课程索引 6–9 分档采样楼梯尺寸，同一段楼梯保持统一几何。最高档还包含目标楼梯的齐平和外挑版本。

![楼梯剖面，标注级高、前沿水平间距、外挑长度与厚度](docs/images/stair-profile.svg)

| 课程索引 | 级高 mm | 前沿间距 mm | 有外挑时的长度 mm | 目标外挑占比 |
| --- | ---: | ---: | ---: | ---: |
| 6 | 80–95 | 280–350 | 0 | 0% |
| 7 | 105–120 | 260–350 | 10–15 | 25% |
| 8 | 130–145 | 250–330 | 10–20 | 40% |
| 9 | 145–160 | 250–320 | 10–30 | 50% |

每档按可用地形列数取整分配外挑楼梯，实际占比可能略有不同。前沿厚度在 20–40 mm 之间采样。前沿间距为 250 mm 时，级高上限为 150 mm。外挑在踏面下面形成可以碰到脚背的边缘，适合检查只靠普通方块楼梯难以暴露的绊脚问题。

**楼梯直行回合。** 在上楼和下楼环境中分别以 50% 的概率选中，整回合沿世界 +X 方向前进，速度从 0.4–1.0 m/s 采样，横移指令为零。训练环境把航向误差换算为偏航角速度指令，允许策略转向纠偏。Viser 直接给角速度，零转向指令没有这层航向闭环。

| [奖励项](legged_gym/legged_gym/envs/cdut_dog/cdut_dog.py) | 权重 | 衡量内容 |
| --- | ---: | --- |
| `stair_heading` | −0.3 | 直行回合的航向误差平方，按弧度计算，30° 封顶 |
| `stair_lateral` | −0.1 | 相对回合出生点的横向位移。前 5 cm 容忍，只对超出的部分平方扣分，50 cm 封顶 |
| `stumble` | −0.1 | 任意足端水平接触力大于垂直接触力绝对值的 5 倍 |
| `collision` | −0.1 | 大腿、小腿等指定部位出现超过阈值的接触 |

只有前两项限于直行回合。表中是配置权重，实际每步还会乘控制周期。选择检查点时建议固定尺寸、指令和起点，比较能否通过、最大横向偏移、接触和停车姿态。平均奖励本身无法说明机器人能否走直。

### 缩小仿真和实机的差异

| 项目 | CDUT 训练配置 | 换机器人时的依据 |
| --- | --- | --- |
| 机体和地面 | 13.5 kg 标称机体，基座附加质量 −1 至 +2 kg，质心与摩擦随机化 | 实际载荷、安装位置和脚垫材质 |
| 电机 | 关节侧标称 Kp/Kd 为 30/1，先量化 J60 增益，再随机化增益和电机强度 | 驱动协议、传动比、电流和速度上限 |
| IMU | 200 Hz 陀螺仪、30 Hz 二阶低通，角速度传输延迟 2–8 ms，重力方向延迟 3–12 ms | 采样时间戳、滤波和姿态解算时延 |
| 关节与动作 | 分腿模拟反馈 1–5 ms、目标执行 1–5 ms，并加入时间抖动 | 各腿反馈时间戳和指令实际生效时间 |
| 抗扰动 | 随机改变机身平面速度 | 观察恢复步数、是否触地和能否重新跟踪 |

MuJoCo 默认对匹配的 CDUT Dog 启用一组固定的硬件模拟参数，可用 `--ideal` 关闭对照。训练随机范围、仿真假设和实机测量值应分别记录。

## 接入自己的机器人

先从同样每腿 3 个主动关节的机型开始。完整命令、配置字段、观测索引和注册代码见 **[接入自己的四足机器人](docs/PORTING.md)**。

1. **准备模型。** 把 URDF 和网格放到 `legged_gym/resources/robots/my_robot/`，检查各连杆质量、惯量、轴向、碰撞体与限位。
2. **新建任务。** 从 [CDUT 配置](legged_gym/legged_gym/envs/cdut_dog/cdut_dog_config.py) 复制自己的配置，设置站立角、脚部与碰撞名称、动作缩放，在 [任务表](legged_gym/legged_gym/envs/__init__.py) 注册 `my_robot`。
3. **对齐执行器。** 对每个关节核对 `q_target = q_default + action_scale × action` 和 `τ = Kp × (q_target − q) − Kd × dq`。小腿额外 2∶1 减速属于 CDUT 机体。其他硬件先关闭 `quantize_j60_pd`，再按自身驱动建模。
4. **对齐观测与关节顺序。** 比较训练时的关节名、URDF 声明顺序、导出 JSON、MJCF 和电机映射。核对 IMU 安装旋转、左右腿位、正方向与零位。改变关节数时还要改观测切片和噪声维度。
5. **验证。** 小规模训练确认更新可运行，再导出并将自己的 MJCF 接入平地场景。按静站、前进、横移、转向、楼梯的顺序检查。更换 ONNX 文件不会自动替换场景机体。

仓库还保留上游 A1、Go2 等示例，本文的验证范围为 `cdut_dog`。部分上游任务需要另行提供执行器网络等资源。

## 致谢与引用

感谢 **[Jungyeon Lee（curieuxjy）](https://github.com/curieuxjy)** 开源 [go2_dreamwaq/dreamwaq](https://github.com/curieuxjy/go2_dreamwaq/tree/main/dreamwaq)。本工程直接基于该独立复现开发，沿用了 CENet、训练流程和任务组织方式。感谢 [legged_gym](https://github.com/leggedrobotics/legged_gym) 与 [rsl_rl](https://github.com/leggedrobotics/rsl_rl) 作者提供并行训练和 PPO 基础，也感谢 [MuJoCo](https://github.com/google-deepmind/mujoco) 与 [Viser](https://github.com/viser-project/viser) 社区提供仿真与可视化工具。

算法来自 I Made Aswin Nahrendra、Byeongho Yu 和 Hyun Myung 的 [DreamWaQ 论文](https://arxiv.org/abs/2301.10602)。研究中使用该方法时，请引用原论文。

```bibtex
@inproceedings{nahrendra2023dreamwaq,
  title     = {{DreamWaQ}: Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination via Deep Reinforcement Learning},
  author    = {Nahrendra, I Made Aswin and Yu, Byeongho and Myung, Hyun},
  booktitle = {2023 IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2023},
  url       = {https://arxiv.org/abs/2301.10602}
}
```

项目自有部分延续 [rcdog_lab](https://github.com/Zhr-ARM/rcdog_lab) 的 [GPL-3.0](LICENSE)。保留 [上游 DreamWaQ MIT 声明](LICENSES/DreamWaQ-MIT.txt)、[legged_gym 许可](legged_gym/LICENSE) 与 [rsl_rl 许可](rsl_rl/LICENSE)。资源来源与适用范围见 [第三方说明](THIRD_PARTY_NOTICES.md)。
