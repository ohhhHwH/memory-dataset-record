# GO2 前沿探索、运动控制与双雷达场景录制

[1. 初始化建图录制](docs/go2-init-map.md) · [控制和联动录制指南](docs/go2-sdk-move.md) · [现场录制与数据格式](docs/方案/5-GO2巡检录制流程.md)

本仓库中的 Explore 可以独立运行，无需启动 Robonix、Atlas 或 Console。全程探索需要 ROS 2 Humble 的 Nav2、slam_toolbox 和重新构建的 SDK2 工作进程。用 `./bin/go2_init_map.sh --explore-all` 只检查起点并导出局部观测。确认场地封闭、无外接线、净空并有急停看护后，执行 `./bin/go2_init_map.sh --explore-all --confirm-clear` 会启动私有 Nav2，持续跟踪前沿目标、避障、重规划，并自动录制和导出。默认跳过数据集校验，只有加 `--validate-dataset` 才执行。全程默认采用 Robonix 的 `frontier_greedy`，不设总时长上限。支持 `--explore-strategy mrtsp` 和 `--resume-map 会话目录`。单雷达可加 `--no-mid360`，已标定双雷达可加 `--mid360-extrinsics 标定文件`。最终检查 `GO2_RESULT`，`BLOCKED` 表示未完成探索。

在 GO2 Jetson 上先执行 `./bin/go2_move.sh build`。用 `./bin/go2_move.sh check --camera` 核对相机、姿态、点云和各方向限制。全程 Explore 会在每个 Nav2 导航段起步前自动关闭 GO2 板载避障，保留 Nav2 碰撞预测和本地近场检查，段末停车后尝试恢复原开关状态。[查看适用范围及回执](docs/go2-init-map.md#板载避障开关)
用 `./bin/go2_move.sh turn-pair --camera` 预览左右转。普通动作命令默认只预览，实机执行条件见指南。

在 Jetson 上用 `./bin/record_session.sh --platform go2 --probe` 检查实时传感器和 ROS 图。
默认只录传感器。加 `--wait-for-motion` 后根据里程计触发，普通录制由独立控制器或现场人员触发。选择 `--sdk-action` 并确认现场净空后，录制器在 rosbag2 就绪后启动指定动作。入口也保留 Lite3 支持。

| 目录 | 职责 |
| --- | --- |
| `bin/` | 保持原有录制入口，加载平台 ROS 环境 |
| `scripts/record_go2.py` | 参数、会话锁、元数据和事件 |
| `scripts/go2/` | 传感器发现、时间窗、位移判定和工作站首测协调 |
| `scripts/go2/explore/` | 独立 SLAM、Robonix 前沿选点、Nav2 跟踪、短步测试与地图存档 |
| `scripts/go2/control/` | 机身与腿部回波过滤、速度监督、姿态与停车检查、前摄和视觉运动估计 |
| `scripts/go2/record_control.py` | rosbag2 就绪后启动 SDK 动作并联动结束 |
| `sdk/go2/` | C++17 官方 SDK2 客户端、速度上限和心跳超时停车 |
| `scripts/assemble_dataset.py`、`scripts/extract_*.py` | 组装原包，分别输出两套点云、两路 IMU、相机、轨迹与记忆节点 |
| `scripts/validate_go2_dataset.py` | 独立核验媒体、时间窗、索引、计数和运动证据 |
| `tests/` | 单元测试和隔离的 ROS 2 端到端测试 |
| `raw/`、`datasets/` | 本机原包和导出数据，Git 忽略 |
| `templates/`、`docs/` | 文件模板、设计文档和操作指南 |

实机测试报告保存在采集工作站的 `docs/reports/` 目录。报告中包含现场信息，和原始数据一起留在本地。

## 离线自测

完整单测需 Linux、Python 3.10 以上、PyYAML、g++、NumPy 和 OpenCV。缺少视觉依赖时跳过视觉测试。集成测试需要 Docker 和包含 ROS 2 Humble、CycloneDDS、slam_toolbox、Nav2、OpenCV 及 PyYAML 的本地镜像，默认使用 `robonix-mapping:latest`，可通过 `GO2_TEST_IMAGE` 指定。测试容器使用 `--network none`，只生成合成传感器数据。测试会打印临时证据目录。

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
./tests/run_go2_init_map.sh
./tests/run_go2_ros.sh
```

默认工作站检查不会连接实机。完整首测说明见[录制流程](docs/方案/5-GO2巡检录制流程.md)。

```bash
python3 -m scripts.go2.first_motion --deployment /path/to/robot-unitree-go2
```
