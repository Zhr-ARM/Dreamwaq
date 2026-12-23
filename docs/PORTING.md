# 接入自己的四足机器人

本文以每腿 3 个主动关节、共 12 个自由度的 `my_robot` 为例。先在 Isaac Gym 中确认关节和接触，再用同一份策略在 MuJoCo 中验证。下文命令均在仓库根目录执行，依赖安装见 [README](../README.md)。

## 1. 保留原任务，新建自己的配置

准备 `legged_gym/resources/robots/my_robot/urdf/my_robot.urdf` 及其引用的网格。可参考 [CDUT 机器人资源](../legged_gym/resources/robots/cdut_dog/)。检查米、千克、弧度单位，核对惯性原点、关节轴、碰撞形状和每个关节的 `lower`、`upper`、`effort`、`velocity`。总质量应包含部署时实际安装的载荷。

复制 [CDUT 配置](../legged_gym/legged_gym/envs/cdut_dog/cdut_dog_config.py)，并将两个配置类改名。

```bash
ENVS=legged_gym/legged_gym/envs
mkdir -p "$ENVS/my_robot"
touch "$ENVS/my_robot/__init__.py"
sed 's/CdutDogCfg/MyRobotCfg/g' "$ENVS/cdut_dog/cdut_dog_config.py" \
  > "$ENVS/my_robot/my_robot_config.py"
```

修改 `my_robot_config.py` 中的这些字段。

| 字段 | 如何填写 |
|---|---|
| `asset.file` | `"{LEGGED_GYM_ROOT_DIR}/resources/robots/my_robot/urdf/my_robot.urdf"` |
| `asset.name` 和 `MyRobotCfgPPO.runner.experiment_name` | 两处都填 `"my_robot"`，让日志写入独立目录 |
| `asset.foot_name` | 用刚体名的公共子串匹配四个脚。若足端通过固定关节连接，确认导入后没有被合并，可参考示例 URDF 的 `dont_collapse` |
| `asset.penalize_contacts_on` 和 `terminate_after_contacts_on` | 分别匹配碰撞扣分部位和触地结束回合的部位，检查是否误匹配足端或外壳 |
| `init_state.pos` 和 `default_joint_angles` | 设置起始高度，并按完整关节名逐项填入站立角。检查零动作时足端位置、姿态与关节余量 |
| `rewards.base_height_target` 和 `desired_foot_height` | 根据站立高度和可用摆腿行程调整 |

在 [任务注册表](../legged_gym/legged_gym/envs/__init__.py) 中添加下面两行。先复用文件中已导入的 `CdutDog` 环境，保留 `MyRobotCfgPPO.runner.vae_class_name = "CENet"`。

```python
from .my_robot.my_robot_config import MyRobotCfg, MyRobotCfgPPO
task_registry.register("my_robot", CdutDog, MyRobotCfg(), MyRobotCfgPPO())
```

若命名或奖励逻辑不同，可在新目录中继承 [CdutDog](../legged_gym/legged_gym/envs/cdut_dog/cdut_dog.py)，再把注册时的环境类换成自己的实现。例如，髋关节偏离惩罚通过名称中的 `hip` 选轴，没匹配到时该项恒为零。

## 2. 对齐电机、观测和时间

**控制。** `stiffness`、`damping`、`action_scale` 和 `asset.armature` 可按关节名子串匹配。让每个关节恰好命中一组参数。位置控制的目标角为 `q_default + action_scale × action`，零速目标下的力矩为 `Kp × (q_target − q) − Kd × dq`，还要受关节侧力矩上限约束。核对减速比、力矩常数、驱动限流与实际可用力矩。

**J60。** 示例对 `_calf_joint` 结尾的关节假定额外 2∶1 减速，在电机侧量化增益。标称关节侧 Kp/Kd 为 30/1.0 时，小腿量化后为 32/0.8。若硬件不同，先在新配置中设置 `control.quantize_j60_pd = False`，再按自己的驱动建模。仿真器的 J60 开关独立于此配置。

**观测。** 当前单帧 45 维，5 帧从旧到新拼成 225 维。推理器以首帧填充初始历史。导出时若已将 RMS 归一化写入 ONNX，外部无需重复归一化。

| 索引（左闭右开） | 内容 |
|---|---|
| `0:3`、`3:6` | 机身坐标系角速度（rad/s）、投影重力方向。水平静止时后者接近 `[0, 0, -1]` |
| `6:9` | 机身指令 `[vx, vy, wz]`，单位为 m/s、m/s、rad/s |
| `9:21`、`21:33` | 相对默认角的关节位置（rad）、关节速度（rad/s） |
| `33:45` | 上一拍策略动作，尚未乘动作缩放 |

若关节数变化，按当前布局每帧为 `9 + 3 × 关节数` 维。除调整 `num_actions`、`num_observations`，还要改写环境中的 `_get_noise_scale_vec`，其中有 45 维断言和固定切片。若增加传感器或改变顺序，同步检查 [观测构造](../legged_gym/legged_gym/envs/base/legged_robot.py)、[导出器](../legged_gym/legged_gym/sim2sim/exporters/export_dreamwaq.py) 和 [推理器](../legged_gym/legged_gym/sim2sim/runtime/policy_runner.py)。

**时间。** 示例策略周期为 `sim.dt × control.decimation = 0.005 × 4 = 0.02 s`。MuJoCo 默认物理步长为 0.002 s，每 10 步推理一次。按实测调整 `domain_rand` 下的陀螺仪滤波、姿态和关节反馈延迟、执行延迟及抖动范围，[ControlDelay](../legged_gym/legged_gym/envs/cdut_dog/control_delay.py) 按关节名中第一个下划线前的前缀分腿，例如 `fl_hip_joint` 与 `fl_calf_joint` 共用同一条腿的反馈时间戳。若采用 `hip_fl` 等命名，需要调整分组逻辑。

## 3. 小规模检查后再训练

```bash
python legged_gym/legged_gym/scripts/train.py \
  --task my_robot --headless --num_envs 64 --max_iterations 2
```

短跑只用于确认初始化和训练更新可执行。检查 Isaac Gym 导入后的 `env.dof_names`、`env.feet_indices`、增益和动作缩放。确认 12 个关节、4 个足端、损失有限，且没有因接触误配导致的连续重置。随后移除 `--num_envs 64 --max_iterations 2`，按显存和训练预算设置正式规模。

## 4. 导出并核对关节顺序

只加载可信的训练产物。请配套使用同一次训练产生的 `model_*.pt`、`env_cfg.yaml` 和 `train_cfg.yaml`。下例将 `RUN` 改成实际目录，`--log_dir` 会选择该目录中编号最大的检查点。

```bash
RUN=legged_gym/logs/my_robot/REPLACE_WITH_RUN_NAME
SIM=legged_gym/legged_gym/sim2sim
python "$SIM/exporters/export_dreamwaq.py" --log_dir "$RUN" \
  --urdf legged_gym/resources/robots/my_robot/urdf/my_robot.urdf \
  --out_dir "$SIM/exported_models/my_robot"
```

**逐项比较训练时的 `env.dof_names` 与导出后 `policy_config.json` 的 `joints.names`。** 导出器按 URDF 文档顺序读取非 mimic 的可动关节。若顺序不同，先让导出器按训练顺序排列关节及其所有参数，再重新导出。单改 JSON 名称会造成增益、默认角和动作错位。PyTorch 与 ONNX 数值一致也无法检出这种物理映射错误。

## 5. 为 MuJoCo 加入自己的机体

1. 参考 [rcdog.xml](../legged_gym/legged_gym/sim2sim/assets/mjcf/robots/rcdog.xml) 在同目录放入 `my_robot.xml`。使用浮动基座，让基座自由关节排在最前。每个主动关节配一个直接力矩电机，示例 `gear="1"`。推理器已经计算 PD 力矩，避免执行器再次施加位置控制。
2. 复制 [flat.xml](../legged_gym/legged_gym/sim2sim/assets/mjcf/scenes/flat.xml) 为同目录的 `my_flat.xml`，将其中的 include 改成 `<include file="../robots/my_robot.xml" />`。其他场景也要分别核对 include。动态外挑楼梯由 [`_nosing_model`](../legged_gym/legged_gym/sim2sim/sim2sim_viser.py) 从 `flat.xml` 构建，切换策略文件不会替换场景里的机体。
3. 在 Sim2Sim 环境中先使用 `--ideal` 排除 CDUT 专用硬件模拟。使用相同的 12 个关节名和 JSON 位置限位时，默认可能自动启用 J60 模拟。查看终端中的 `J60 emulation` 确认实际状态。

```bash
SIM=legged_gym/legged_gym/sim2sim
python "$SIM/sim2sim_viser.py" --model "$SIM/exported_models/my_robot" \
  --scene my_flat --ideal --headless_steps 250 --cmd_vx 0
```

先看零指令下的机身高度、关节姿态和峰值力矩。再把 `--cmd_vx 0` 改为 `--cmd_vx 0.3`，检查速度方向和横向漂移。交互查看时移除 `--headless_steps 250`，加上 `--host 127.0.0.1`，在网页里给指令。

推理器可按同名关节重排数据。电机零位、正负方向、传动比、腿位和 IMU 安装方向仍需单独核对。仿真通过仅说明这套模型与策略在所测场景下能配合工作。
