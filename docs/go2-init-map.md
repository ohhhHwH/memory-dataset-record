# 1. 初始化建图录制

在 GO2 Jetson 的 `~/memory-dataset-record` 中运行。每次使用独立的会话目录和 ROS 命名空间，不加载或覆盖 Console 里的旧地图。

## 一条命令启动探索、建图、录制与导出

**验证范围**　已用 ROS 2 Humble 的真实 Nav2、slam_toolbox 和模拟底盘验证探索、动态绕障与导出。此版本尚未在 GO2 上试跑。开录成功、导出局部地图或看到前沿候选，均不能单独证明机械狗已经移动或覆盖整个场地。

**以下命令可以让实机连续移动。** 先确认站稳、无外接线、场地平整、通道和盲区无人、有人全程看护并可急停。将测试区域与楼梯、开放门口、公共通道等隔离。程序没有电子围栏，按传感器所见的可达前沿选点。需要提前终止时，在板端另一终端运行 `~/memory-dataset-record/bin/go2_move.sh stop`。紧急情况直接使用现场急停。

```bash
~/memory-dataset-record/bin/go2_init_map.sh --explore-all --confirm-clear
```

全程模式需要 ROS 2 Humble 的 `ros-humble-navigation2`、`slam_toolbox` 和支持连续速度的 SDK2 工作进程。升级后先在 Jetson 上运行 `./bin/go2_move.sh build`。可用下列命令只核对 Nav2 依赖，不会起动底盘。

```bash
cd ~/memory-dataset-record
source /opt/ros/humble/setup.bash
python3 -c 'from scripts.go2.explore.nav2 import check_install; check_install()'
```

程序自动分配地图名和会话号，也可用 `--map lab_01` 指定地图名。开录前检查底盘、姿态、电量、前摄和 Nav2 依赖。录制开始后，私有 Nav2 接收 SLAM 地图和实时扫描。探索器默认观察 3 秒，选择面向前沿的目标位姿，交给 `NavigateToPose`。每段结束后核实停车，等待新的 SLAM 匹配和地图再选点。全程默认不设总时长或步数上限。可用 `--explore-timeout` 指定总秒数，0 表示不限时。每个目标的时间预算随路径长度增长。

查看终端的 `GO2_RESULT` 和退出码。导出目录 `datasets/<地图名>/session_NNN/` 下的 `result.json` 记录状态与路径，`validation.json` 记录校验结果。Nav2 模式下 `attempts` 是尝试次数，`steps` 是观测到 SDK Move 的导航段数，`goals_reached` 是核验通过的前沿目标数。原地补扫和受阻的导航段不计入已到达前沿。

| 退出码 | 结果 | 输出 |
| --- | --- | --- |
| 0 | 至少到达一个经核实的前沿目标，最终为 `no_frontiers` 或 `visited` | 自动导出数据集与 `map/`，通过完整性校验 |
| 2 且 `stage=preflight` | `BLOCKED`，开录前检查受阻 | 没有新原包、地图或数据集。检查姿态、电量、前摄和测距数据是否可用 |
| 2 且有导出路径 | `BLOCKED`，起点或途中受阻 | 保留局部地图和观测数据，已执行的每一步仍须通过独立运动和停车校验 |
| 其他异常或缺少 `GO2_RESULT` | 参数、录制、运动、导出或校验失败 | 查看终端和对应原包事件日志，未完成的原包仅供排查 |

去掉 `--confirm-clear` 可用同一入口只检查起点、保存并校验局部观测，底盘不会获得运动控制权。若规划已有动作建议，会报告 `confirmation_required`。原始数据在 `raw/session_NNN/`。常规观察或指定步数的短测仍按下文分步导出。

## 探索策略、续建和双雷达

默认 `frontier_greedy` 先找 6 米内的候选，再看全图。系统记录沿途位姿、到达和失败的前沿，给较大的剩余前沿一次近距离复看机会。有前沿但选不出可达观测点时，默认策略会尝试原地补扫，每圈分四个 90° 目标，最多两圈。补扫过程中仍检查障碍和停车回执。选择 `--explore-strategy mrtsp` 后，探索器对选点用的地图副本去噪，按可通行路径和朝向安排访问顺序，必要时减小目标额外留白再回退到贪心选点。

以下示例只做规划和录制。实动前核对旧图中的实际站位、朝向和现场条件。续建时在 `--resume-map` 后填写已有数据集或原包的会话目录。程序核对五个地图文件的摘要，复制后用 slam_toolbox 的 `deserialize_map` 读入位姿图，在新会话中继续建图。省略 `--initial-pose` 时从旧图首节点开始。参数依次为旧图中的 x、y（米）和航向（弧度）。只使用来源可信、版本兼容的位姿图。历史轨迹和失败名单不会继承。

```bash
./bin/go2_init_map.sh --explore-all --explore-strategy mrtsp
./bin/go2_init_map.sh --explore-all --resume-map datasets/lab_01/session_007 --initial-pose 0 0 0
./bin/go2_init_map.sh --explore-all --no-mid360
```

默认双雷达录制，机载雷达负责建图。只有机载雷达时加 `--no-mid360`。双雷达已标定时，使用 `--mid360-extrinsics FILE.yaml` 将外部点云加入实时扫描、SLAM 和近场检查。标定文件中的 `source_frame` 是 MID-360 的实际坐标系，`translation_xyz_m` 是在 `base_link` 下的三维平移，`rotation_xyzw` 是从该传感器转入 `base_link` 的单位四元数。UDP 使用 `--mid360-frame` 指定的坐标系，默认 `mid360`。记录原始数据的同时按主机接收时间合入最近 100 毫秒的点，缺失或过期时继续使用机载雷达。检查 `map_saved.mid360_points` 确认有效融合点数。双雷达没有共用硬件时钟，接收时间配对存在误差。

## 自身回波和近场保护

- 建图、导航扫描和近场检查共用机身过滤规则。固定躯干按 `base_link` 几何范围过滤，大腿、小腿和脚的位置根据 `/lowstate` 的 12 个关节角计算。机载雷达一帧约 63 毫秒，程序通过 `/utlidar/robot_odom` 对齐时钟，按逐点 `time` 匹配相差不超过 12 毫秒的关节反馈。反馈越界、最新反馈超过 80 毫秒或无法对齐时保留可疑点。没有逐点时间字段的点云仍使用最新有效姿态。原始录包和既有占据格保持不变。
- 默认对本机 UTLidar 的下扫近地点做双向扫描复核。反向扫描需要在该点下方及同一射线更远处分别测到至少两个地面点，两处高度中位数相差不超过 5 厘米。反向扫描也看见同一低矮物体时保留。缺少相应字段或证据不足时不剔除该点。首帧建图最多等待一个 365 毫秒的历史窗口。可用 `GO2_PAIRED_SWEEP_FLOOR=0` 做关闭对照，旧参数 `--flat-floor` 仍可显式启用。检查 `control_status` 或 `map_saved` 中的 `leg_returns` 和 `floor_pairs` 了解过滤数量。
- 开阔通道中，远处落点可能分布在通道外侧。前方没有通道内落点时，程序检查同帧实测射线是否在前方 0.72 米处同时穿过中央 5 厘米及左右外侧各三分之一的区域。全部满足时采用中央射线的实测前向距离。近障碍优先，后方盲区规则不变。扫描过稀时仍检查近场，禁止该帧更新地图或清除未知格。
- 前进时检查前方 0.72 米的实时回波，原地转向时检查半径 0.58 米的区域。曲线行走额外检查未来 0.6 秒的机身外廓、转弯和漂移余量。只有起点经现场确认的转身区域及实际穿过未知格的新鲜雷达射线可用于补足盲区。现场确认的区域固定在起点，实测障碍始终生效。
- 近场否决时先停车和取消当前目标。确认 SDK 停车、里程计静止且控制反馈完整后才重新选点。全程模式遇到较大的 SLAM 校正时，停车并等新地图后重规划。沿用上游的连续五次导航失败及连续 180 秒自由面积未增长超过 1 平方米的停止条件，报告局部结果。SDK 继续执行原有的站姿、电量、通信、急停和独占控制检查。

## 首次小场地测试

1. 选择平整、无台阶的场地，让 GO2 站稳，拔掉外接网线和充电线，确认周边及盲区无人员和障碍物。现场有人看护并备好官方急停。不要同时开启导航、手柄移动或其他程序运控。
2. 通过 Wi-Fi 登录 Jetson，先检查数据源和可用空间。首次或更新 SDK 工作进程后需要构建。下列命令不会发送移动指令。

```bash
cd ~/memory-dataset-record
df -h .
./bin/go2_move.sh build
./bin/go2_move.sh check --camera
./bin/go2_init_map.sh --map lab_01 --probe
```

预检启动临时 SLAM，确认地图、位姿、变换和传感器有消息后退出，不创建数据会话。检查 `GO2_MAPPING`、`GO2_TOPICS` 和 `GO2_UDP`，同时检查运控的 `control_clearance.issues`。预检通过不代表现场可通行。

3. 可先录一次静止基线。默认观察 3 秒，另计存图与进程退出时间。用输出的会话编号检查 `frontier_plan` 中的建议方向和目标。无有效前沿时不会盲目旋转。

```bash
./bin/go2_init_map.sh --map lab_baseline --observe-seconds 3
```

4. **以下是可选的单段实机测试。** `--explore-steps` 保留短动作模式，不启动 Nav2。规划器可选前进、左转或右转，不能指定一定前进。每段名义平移不超过 8 cm，或转角不超过 0.2 rad（约 11.5°）。实际位移取决于起步、步态和停车反馈。

```bash
./bin/go2_init_map.sh --map lab_01 --explore-steps 1 --explore-timeout 45 --confirm-clear
```

5. 需要更多短动作时，可另开一轮设置 `--explore-steps 3`。连续导航使用 `--explore-all`。只有该模式接入 Nav2。

运行中看终端的 `GO2_EXPLORE` 行或在另一个终端查看当前会话的 `exploration_events.jsonl`。按 Ctrl-C 可取消整轮，另一终端也可运行 `./bin/go2_move.sh stop` 请求停止。紧急时直接使用现场急停，不等待网络。中断、超时、数据过期、控制回执异常或存图失败的会话标记为 `incomplete`，只留作排查。

## 执行顺序

- 在私有命名空间 `/go2_init_<会话前缀>` 启动 Humble 的 `slam_toolbox` 在线建图。机身点云 `/utlidar/cloud_base` 和里程计 `/utlidar/robot_odom` 使用原始时间戳近似配对，最大时间差 50 ms。投影为 720 束 LaserScan。机身点、地面及高度范围之外的点不参与二维投影。私有 TF 链为 `map → odom → base_link → go2_init_laser`。
- 地图分辨率为 5 cm。机载点云有递增的秒数偏移字段 `time` 时，根据配对里程计的平面速度和角速度做逐点运动补偿。记录全速 `scan` 和实际送入建图器的 `slam_scan`。平移和转向分别触发关键帧。静止时从 350 毫秒内至多 6 帧同姿态点云取最近回波，移动时对齐至多 4 帧并只补缺失束。原始扫描覆盖范围不足时用未知格扩展地图边界，保证机器人位姿在图内。
- 录制器检查前摄、配置的点云和 IMU、里程计、地图、地图位姿、生命周期及 TF。MID-360 支持 ROS PointCloud2、Livox CustomMsg 和 UDP。等待 rosbag2 完成订阅并开窗后才执行探索。初始化模式不能混用外部运控、移动触发和 `--duration`。
- 全程按 0.2 米间隔量化位姿。只在选点副本上补足已走轨迹周围 0.4 米和当前位姿周围 0.6 米内的未知格，并叠加最近 5 秒内全局代价图的致命障碍。前沿聚类至少 8 格，常规选点绕过已尝试前沿周围 1 米。复看要求至少 20 格。原图用于覆盖统计和近场核查。NavFn 使用 A* 并允许跨越静态地图的未知空隙。实际运动须通过实时净空检查。行为树每秒重规划一次，Regulated Pure Pursuit 以 20 Hz 跟踪路径。配置见 `scripts/go2/explore/nav2.yaml` 和 `navigate.xml`。
- 控制器只向会话内的 `tracking_velocity` 发布。只有当前目标已获接收且控制发布者唯一时，监督进程才可将实时指令交给 SDK2。线速度上限 0.12 m/s，角速度上限 0.25 rad/s，禁止倒退和侧移。SDK2 工作进程拒绝超过 100 毫秒的控制包，开始接收指令后 180 毫秒内没有新包就停车，不重复旧速度。跟踪期间检查电量、姿态、关节、前摄新鲜度、里程计方向、机身漂移和 SDK 请求回执。全过程不接入公共 `/cmd_vel`，Nav2 故障时停止探索。
- `step_limit` 表示短测用完预算，`observe_only` 表示只观察。全程模式在事件中以 `step_limit=-1` 表示不按总步数停止。`no_frontiers` 和 `visited` 只说明当前地图中已无符合条件的候选。实际覆盖范围仍应结合地图和现场边界复核。
- 停止探索后在录制窗内请求位姿图序列化。rosbag2 刷盘后从窗内提取最后一张有效占据栅格，校验文件、动作和会话身份。地图以会话 ID 和 `map_ref.observed.generation` 区分。板端使用 Robonix 的 `MapLifecycle` 消息，缺少 IDL 的独立测试环境使用私有的 JSON 字符串话题。

## 文件和验收

将示例中的 007 换成刚完成的会话编号。在已加载 ROS 2 Humble 和相应自定义消息的终端运行。

```bash
source /opt/ros/humble/setup.bash
python3 scripts/assemble_dataset.py -s 007
python3 scripts/validate_go2_dataset.py datasets/lab_01/session_007 --decode-media
```

| 路径 | 内容 |
| --- | --- |
| `raw/session_007/` | rosbag2、元信息、按需生成的 MID-360 UDP 原包 |
| `exploration_events.jsonl` | 原包中的选点、姿态、候选数、已知自由面积、执行结果和存图事件 |
| `recording_events.jsonl` | 全程探索的 `frontier_plan` 与 `navigation_leg`，包含目标、到达位姿、时间窗、指令数、停车和里程计反馈 |
| `explore_step_NNN.jsonl` | 仅定步短测，保留各短动作的 SDK 原始事件 |
| `map/occupancy.yaml`、`map/occupancy.pgm` | 二维地图参数和可查看的灰度栅格 |
| `map/grid.bin` | ROS 原始行序的有符号 int8 栅格，−1 未知，0 至 100 为占用值 |
| `map/map.posegraph`、`map/map.data` | slam_toolbox 的位姿图与配套数据。重载需要兼容的工具版本 |
| `datasets/lab_01/session_007/` | 组装后的上述地图文件、`map_pose.csv`、TF、传感器文件、索引和数据清单 |

检查 `recording_status=complete`、`init_map.status=PASS`、`steps`、`reason`、`map_snapshot.known_cells` 和每路计数。校验器会核对 5 个地图文件的 SHA-256、轨迹时间范围、动作顺序与停车回执。全程模式还会比对各段里程计位移及转角，并用停车后的 `map_pose.csv` 核实到达目标。`--require-motion` 另外要求连续三条水平位移至少 4 cm 的里程计记录。定步短测可通过转向补图，需同时核对 `delta_xy_m_yaw_rad` 和转向的视觉事件。

## 迁移范围和离线复现

前沿逻辑移植自 [Robonix skill-explore-rbnx 的 frontier、strategies 和 map_opt](https://github.com/syswonder/skill-explore-rbnx/tree/e30faa7fd850a4b03dcc9ec8b6d7f2cca801ff70)，保留了 [上游许可证](../scripts/go2/explore/vendor/LICENSE)。建图采用 [service-map-rbnx 的 slam_toolbox 路线](https://github.com/syswonder/service-map-rbnx/tree/bd90230)。本项目将探索循环嵌入录制器，直接调用本机 SLAM、Nav2 和受监督的 SDK2 工作进程，不依赖 Atlas、MCP 或 Scene。本地流程负责几何探索，不包含语义识别或 Console 地图注册。原有外部服务模式仍可通过 `./bin/record_session.sh --platform go2 --session-type exploration --map NAME` 使用。

运行环境为 ROS 2 Humble、Cyclone DDS、slam_toolbox、message_filters、NumPy、OpenCV、PyYAML 及已有 GO2 采集组件。实动还需要板载 SDK2 和 ROS 域 0。工作站上使用带 ROS 2 Humble、slam_toolbox 和 Nav2 的本地镜像，默认 `robonix-mapping:latest`。可用 `GO2_TEST_IMAGE` 改名。

```bash
./tests/run_go2_init_map.sh
./tests/run_go2_ros.sh
```

测试容器只含回环网卡，不挂载实机 SDK 工作进程。第一套用合成房间和真实 SLAM 验证转向补图、数据集导出、地图损坏、点云中断、取消及预检。完整命令用例只在隔离的临时副本里替换预检和底盘接口，真实 Nav2 的速度驱动模拟传感器。另测近场否决取消、动态障碍绕行、两道 1 米门的连续穿越、原地补扫、标定点云和旧图续建。模拟导出目录标注 `SIMULATION_ONLY.txt`。第二套回归普通 ROS 和 UDP 双雷达录制。测试输出的临时目录保留样本和日志，模拟结果不代表实机已经验证。
