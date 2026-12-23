# 从 DreamWaQ 检查点到 MuJoCo + Viser

在 Isaac Gym 里训练出一个检查点后，可以用同一份策略驱动 MuJoCo 中的 CDUT Dog。先在平地检查动作和关节映射，再切换到坡道或楼梯。全部命令从[仓库根目录](../../../README.md)执行。仓库不附带训练权重。

## 导出 ONNX 和 JSON

使用根目录中的[训练和导出依赖](../../../requirements.txt)。只加载自己训练或来源可信的检查点和 YAML，旧训练格式中含有序列化的 Python 对象。将 `RUN` 改为自己的训练目录，确认其中有同次训练的 `env_cfg.yaml`、`train_cfg.yaml` 和 `model_*.pt`。

```bash
SIM=legged_gym/legged_gym/sim2sim
RUN=legged_gym/logs/cdut_dog/Dec18_13-07-01_
python "$SIM/exporters/export_dreamwaq.py" \
  --log_dir "$RUN" --out_dir "$SIM/exported_models/cdut"
```

- `--log_dir` 按轮数选取最新的检查点。指定某一轮时，将它和目录参数换成 `--checkpoint "$RUN/model_10000.pt"`。
- 导出器从训练配置解析 URDF。若旧配置中保存的绝对路径已失效，加上 `--urdf legged_gym/resources/robots/cdut_dog/urdf/cdut_dog_mid360.urdf`，并确保机体与训练一致。
- 若省略 `--out_dir`，导出结果放在 `sim2sim/exported_models/<训练目录名>_iter<轮数>/`。使用不同的目录名保留多份策略。
- [导出器](exporters/export_dreamwaq.py)在 CPU 上比较十组输入的 PyTorch 和 ONNX Runtime 输出，动作与速度的最大绝对误差均应小于 `1e-4`。这个检查只能验证数值转换，仍需独立核对关节映射与物理参数。

导出结果包含 `policy.onnx` 和 `policy_config.json`，请成对复制。JSON 记录模型校验值、关节顺序、控制周期、观测排列及缩放系数。

## 在平地检查

仿真可用单独的 Python 环境，不依赖 Isaac Gym 或 PyTorch。可调楼梯使用 MuJoCo 的 `MjSpec` 接口。

```bash
SIM=legged_gym/legged_gym/sim2sim
python -m pip install -r "$SIM/requirements.txt"
MODEL="$SIM/exported_models/cdut"
python "$SIM/sim2sim_viser.py" --model "$MODEL" \
  --scene flat --headless_steps 150 --cmd_vx 0
```

检查输出中的模型名、`J60 emulation`、机身高度和 `Fallen`。CDUT Dog 以 50 Hz 执行策略，150 个控制步对应 3 秒。站立正常后可将 `--cmd_vx` 改为 `0.5` 检查前进。若 MuJoCo 找不到网格，检查 [CDUT Dog 网格](../../resources/robots/cdut_dog/meshes) 目录是否完整，并保留仓库的相对目录结构。

## 在浏览器里看运动

```bash
python "$SIM/sim2sim_viser.py" --model "$MODEL" \
  --host 127.0.0.1 --port 8080 \
  --scene stairs_nosing --stair_mm 148 283 20 30
```

打开 [http://127.0.0.1:8080](http://127.0.0.1:8080)。服务器远程运行时，在本机用 `ssh -N -L 8080:127.0.0.1:8080 user@server` 转发端口。若端口已占用，以终端打印的实际端口为准。

1. 初始速度为零。先确认站姿，点击「前进」给出 0.5 m/s，点击「快走」给出 1.0 m/s。两者都是目标速度。横移和偏航角速度可用滑块调节。
2. 点击「站立」，在「模型与地形」切换场景。场景切换会重置机体，速度滑块保留原值。可调楼梯支持「应用尺寸并重置」和「随机生成并重置」。
3. 用「刷新导出模型列表」重新扫描 `exported_models/*/policy_config.json`。也可把 `--model` 指向仓库外的绝对目录或 JSON 路径，即使本地没有 `exported_models/` 也能运行。

| `--scene` | 测试内容 |
| --- | --- |
| `flat` | 静站、直行、转向和扰动恢复 |
| `stairs_up_down` | 10 cm 和 14 cm 楼梯 |
| `stairs_148_283` | 固定楼梯，级高 148 mm，进深 283 mm，上下各 6 级 |
| `stairs_nosing` | 可调外挑楼梯，上下各 10 级 |
| `slopes` | 12° 和 18° 坡道、侧坡 |
| `discrete_obstacles` | 离散障碍块 |
| `mixed_parkour` | 组合地形 |
| `robocon2027` | 赛场模型 |

`--stair_mm` 只影响 `stairs_nosing`。四项依次为级高、相邻踏面前沿的水平间距、外挑长度、前沿厚度，单位均为毫米。范围依次为 80–160、250–350、0–30、20–40。把外挑设为 0 可在相同级高和间距下对照普通楼梯。比较策略时，同时记录起步点、指令、横向偏移、是否通过以及停车姿态。

## J60 模拟与其他机器人

[仿真器](sim2sim_viser.py)在关节名称匹配 CDUT Dog 的 12 个关节、JSON 含 `dof_pos_limits` 时默认启用 J60 模拟。可用 `--ideal` 关闭，或在面板切换「模拟实机反馈与关节控制」。切换时机器人会重置。

| 项目 | CDUT Dog 仿真假设 |
| --- | --- |
| 陀螺仪 | 200 Hz 采样，30 Hz 二阶低通 |
| 反馈延迟 | 陀螺仪 5 ms，重力方向 7.5 ms，关节反馈 2 ms |
| 执行延迟 | 目标角下发延迟 3 ms |
| 电机 | 按 J60 编码量化 PD，假设小腿额外减速比为 2∶1 |
| 关节限制 | 目标角按关节范围裁剪，默认变化率为髋、大腿 30 rad/s，小腿 25 rad/s |

以上是用于对照的固定参数。低通滤波还会引入与频率有关的相位滞后。其他机型即使关节同名，也建议先用 `--ideal`，再根据实际执行器、传感器和时延调整仿真假设。

[推理器](runtime/policy_runner.py)按关节名重排策略与 MuJoCo 执行器的顺序。导出时读取 URDF 内可动且无 mimic 的关节声明顺序，应与训练时的关节顺序逐项对照。若更换机器人，还须更新 [MJCF](assets/mjcf/robots/rcdog.xml)、关节零位、轴向、PD、动作缩放和限位。详见[自研机器人接入指南](../../../docs/PORTING.md)。

当前 CDUT Dog 的模型输入为按时间从旧到新排列的 5 帧观测，每帧 45 维，共 225 维。导出的 ONNX 已包含训练时使用的 RMS 归一化、CENet 编码器和 Actor。其他算法接入时，应核对 JSON 的 `observation.terms`、`history_len`、`history_order`、`onnx_io` 和 `joints` 与模型一致。新增观测类型需在推理器中实现对应的数据来源。
