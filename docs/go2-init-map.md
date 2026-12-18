# 1. 初始化建图录制

在 GO2 Jetson 的 `~/memory-dataset-record` 中运行。启动脚本在本地运行移植后的 Explore、slam_toolbox、Nav2 和录制器。无需启动 Robonix、Console、Atlas、MCP 或 Scene。板端仍需本地安装的 Unitree SDK2、ROS 消息、相机桥和底盘配置，路径由 `GO2_DEPLOY_DIR` 指定。每次使用独立的会话目录和 ROS 命名空间。

[查看本次实机前修复说明和日志核对项](reports/go2-ready-20261217/index.html) · [查看 12 月 16–17 日实机探索复盘](reports/go2-explore-postmortem-20261217.html)

[查看实机记录、93 项行为对照与四处修复说明](reports/go2-explore-20261216/index.html)

## 一条命令启动探索、建图、录制与导出

**实机验证进度**　2026 年 12 月 18 日已在 GO2 上执行 Nav2 转向、前进、录制和局部地图导出。本轮最大原始位移为 2.508 米，尚无通过 10 米门槛的完整探索记录。[查看实测轨迹与问题定位](reports/go2-rear-20261218.html)

**以下命令可以让实机连续移动。** 先确认站稳、无外接线、场地平整、通道和盲区无人、有人全程看护并可急停。将测试区域与楼梯、开放门口、公共通道等隔离。程序没有电子围栏，按传感器所见的可达前沿选点。需要提前终止时，在板端另一终端运行 `~/memory-dataset-record/bin/go2_move.sh stop`。紧急情况直接使用现场急停。

```bash
~/memory-dataset-record/bin/go2_init_map.sh --explore-all --confirm-clear
```

全程模式需要 ROS 2 Humble 的 `ros-humble-navigation2`（含 NavFn 和 `nav2_smac_planner`）、`slam_toolbox` 和支持连续速度的 SDK2 工作进程。升级后先在 Jetson 上运行 `./bin/go2_move.sh build`。可用下列命令只核对 Nav2 依赖，不会起动底盘。

```bash
cd ~/memory-dataset-record
source /opt/ros/humble/setup.bash
python3 -c 'from scripts.go2.explore.nav2 import check_install; check_install()'
```

程序自动分配地图名和会话号，也可用 `--map lab_01` 指定地图名。开录前检查底盘、姿态、电量、前摄和 Nav2 依赖。录制开始后，私有 Nav2 接收 SLAM 地图和实时扫描。探索器默认观察 3 秒，选择面向前沿的目标位姿，交给 `NavigateToPose`。每段结束后核实停车，等待新的 SLAM 匹配和地图再选点。全程默认不设总时长或步数上限。可用 `--explore-timeout` 指定总秒数，0 表示不限时。每个目标的时间预算随路径长度增长。全程模式可用 `--explore-max-speed` 指定单次任务前进速度上限，单位 m/s，取值大于 0 且不超过 0.25，默认 0.25。这个值只对当前会话生效。默认速度下，每个前沿目标的预算取 60 秒与路径每米 7 秒的较大者。请求低速时按 0.25 除以所请求速度的比例延长路径预算。

全程移动探索会主动检查后方。程序在 SLAM 原始地图上检查正后方左右各 45°、距机身中心 0.6 至 1.6 米的 61 个方向。对每个方向只统计到首个障碍，已知格占比达到 80% 即认为该方向已观测。若已观测方向不足 70%，优先朝实测空间较宽的一侧执行 Nav2 `Spin`。以原始里程计朝向为基准分两段转到 90° 和 180°，每段停车，等新点云匹配和地图更新，再复算原区域的覆盖率。通过复核的短时中断会从剩余角度继续。若有实际阻挡则重新规划。每个补扫点周围 1.2 米内不重复自动补扫，仍允许 Explore 自己发起环扫。

`--verified-start-turn` 只适用于现场已实测能原地整圈转向的起点。它只用于起点的纯转向，机身中心偏离起点达到 0.12 米或开始平移后失效。未知格不改成空闲格，实测回波、占据格、Nav2 碰撞预测、运动异常和急停仍会中断动作。没有实测记录时保留正常的起点范围检查。

需要指定开场整圈扫描时加 `--initial-sweep`。四段目标相对开场方向为 90°、180°、270° 和 360°，每段使用当前机身中心并只接收纯角速度。转向与平移使用独立的私有速度话题。

起点两侧空间窄、正前方有已观测空地时，可以在全程移动命令中加 `--initial-forward`，与 `--initial-sweep` 二选一。程序沿当前朝向从地图计算起步距离，上限取转身半径，终点预留前向停车距离。它先向 Nav2 查询路径，若绕行或偏离直线超过一格则尝试更近的目标。实时点云、扫掠检查和 Nav2 控制器继续工作。无法直行时保留原有探索流程。日志 `GO2_DEPARTURE` 记录候选距离和跳过原因。起步段记为 `departure`，停车后重新规划，起步不增加已访问前沿数。

查看终端的 `GO2_RESULT` 和退出码。导出目录 `datasets/<地图名>/session_NNN/` 下的 `result.json` 记录状态与路径。默认自动录制和导出，`dataset_validation=deferred`，不启动校验器，也不生成 `validation.json`。Nav2 的 `attempts` 表示尝试次数，`commanded_legs` 表示发出 SDK Move 的段数，`goals_reached` 表示控制器确认的到达前沿数。未校验时 `steps` 为 `null`。

**建图验收最低 10 米**　同一录制窗内分别计算 `odometry.csv` 和 `map_pose.csv` 离各自起点的水平距离。每个来源都要连续 3 个样本达到 10 米，还需有非旋转平移记录。取两路持续位移的较小值作为 `distance_m`。另列 `verified_travel_m`，仅在已停车确认的平移段中按持续位置分段估计，取两路每段的较小值后求和。累计路程不替代离起点位移。计划路径、转向指令数和原地抖动都无法单独通过验收。

导出会写入 `map_validity.json` 和 `dataset_manifest.yaml`。即使跳过媒体校验，距离未达标的全程录制也会在 `result.json` 标为 `INVALID`，并保留 `exploration_reason`。控制器终态、是否完成导出、距离达标和完整探索验收分别记录。短测和原始传感器记录仍可用于诊断。

显式加 `--validate-dataset` 才会在导出后运行离线校验并生成 `validation.json`。此时导出结果的 `steps` 表示里程计确认持续平移的段数。原包事件与 `init_map.steps` 保留原来的指令段编号，便于复核历史数据。每段独立检查录制窗内的里程计，连续 3 个样本距段起点至少 4 厘米才算持续平移。原地补扫不算平移。到达前沿还需检查 Nav2 终态、停车回执、目标位置和朝向。`verified_frontiers` 统计有持续平移证据的已到达前沿。

| 退出码 | 结果 | 输出 |
| --- | --- | --- |
| 0 | 位移达标且至少到达一个前沿，最终为 `no_frontiers` 或 `visited` | 默认 `RECORDED` 表示已录制和导出。启用校验且通过时才返回 `PASS` |
| 2 且 `stage=preflight` | `BLOCKED`，开录前检查受阻 | 没有新原包、地图或数据集。检查姿态、电量、前摄和测距数据是否可用 |
| 2 且有导出路径 | `INVALID` 表示距离不足或缺少平移证据，`BLOCKED` 表示已达距离要求但探索受阻 | 保留局部地图与原始录制 |
| 其他异常或缺少 `GO2_RESULT` | 参数、录制、运动、导出或校验失败 | 查看终端和对应原包事件日志，未完成的原包仅供排查 |

去掉 `--confirm-clear` 可用同一入口只检查起点、保存局部观测，底盘不会获得运动控制权。若规划已有动作建议，会报告 `confirmation_required`。原始数据在 `raw/session_NNN/`。常规观察或指定步数的短测仍按下文分步导出。

## 板载避障开关

仅在已确认的全程 Explore 中，程序在每个 Nav2 导航段开始前配置板载避障，包括开场环扫的每个转向目标。升级程序后需在 Jetson 上重新执行 `./bin/go2_move.sh build`，使 SDK 工作进程与 Python 端使用同一版协议。启动参数不变。只观察、预检、停止、独立短动作和定步短测均不改动此开关。

步态稳定后，程序使用 [Unitree SDK2 的 GO2 避障客户端](https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/robot/go2/obstacles_avoid/obstacles_avoid_client.hpp) 读取当前值。原来开启时关闭并回读，原来关闭时保持不变。控制台的 `GO2_AVOIDANCE before` 给出原值，发生写入时再看 `verify`。未确认关闭则本段不发 Move。完成的 `navigation_leg` 记录 `onboard_avoidance_off_at_start=true`，实际位移仍看里程计。

程序继续使用 SportClient 运动，保留 Nav2 碰撞预测、实时点云与栅格复核、接管和心跳停车。正常结束、取消或通信异常进入停车流程后，若本段尝试过关闭，工作进程会恢复开启并回读。若恢复未确认，探索退出。遇到掉电、强制杀进程或恢复报错，需现场核实开关。详见[本次设置与日志说明](reports/go2-nav2-avoidance.html)。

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

- 转向检查采用板端步态包络，半长 0.40 米、半宽 0.25 米。点到矩形的欧氏距离用于判定 0.05 米余量。Nav2 全局和局部代价地图使用包住圆角的 16 边形，余量已经计入顶点。栅格检查另计半格对角线和相邻采样间的位移上界。只在纯转向且整个轮廓仍处于起点已确认的固定区域内时，才直接采用该区域的盲区确认。当前占据格、实时点云、位移和速度监视始终生效。
- 本机 UTLidar 对齐 `cloud` 与 `cloud_base` 后测得射线原点为 `base_link` 中的 (0.28216, 0, 0) 米。部分近场回波的终点在腿外，视线却被前腿挡住。对具有逐点时间的机载雷达数据，程序用射线采集前后的两份关节反馈分别求交。两份反馈间隔至多 12 毫秒，且射线都必须穿过同一前大腿的 URDF 碰撞盒内部。计算时将盒子各面内缩 3 毫米，并要求内部线段至少长 5 毫米，保留擦边点。缺少夹住采集时刻的反馈时跳过这项过滤。MID-360 使用独立视点，不套用机载雷达的遮挡判断。`thigh_occlusions` 是 `leg_returns` 的子集。被剔除的射线不提供空闲证据。
- 建图、导航扫描和近场检查共用机身过滤规则。固定躯干按 `base_link` 几何范围过滤，大腿、小腿和脚的位置根据 `/lowstate` 的 12 个关节角计算。机载雷达一帧约 63 毫秒，程序通过 `/utlidar/robot_odom` 对齐时钟，按逐点 `time` 匹配相差不超过 12 毫秒的关节反馈。反馈越界、最新反馈超过 80 毫秒或无法对齐时保留可疑点。没有逐点时间字段的点云仍使用最新有效姿态。原始录包和既有占据格保持不变。
- 默认对本机 UTLidar 的下扫近地点做双向扫描复核。反向扫描需要在该点下方及同一射线更远处分别测到至少两个地面点，两处高度中位数相差不超过 5 厘米。反向扫描也看见同一低矮物体时保留。缺少相应字段或证据不足时不剔除该点。首帧建图最多等待一个 365 毫秒的历史窗口。可用 `GO2_PAIRED_SWEEP_FLOOR=0` 做关闭对照，旧参数 `--flat-floor` 仍可显式启用。检查 `control_status` 或 `map_saved` 中的 `leg_returns` 和 `floor_pairs` 了解过滤数量。
- 开阔通道中，远处落点可能分布在通道外侧。前方没有通道内落点时，程序检查同帧实测射线是否在前方 0.72 米处同时穿过中央 5 厘米及左右外侧各三分之一的区域。全部满足时采用中央射线的实测前向距离。近障碍优先，后方盲区规则不变。扫描过稀时仍检查近场，禁止该帧更新地图或清除未知格。
- 前进时检查前方 0.72 米的实时回波，全程模式下原地转向先筛出半径 0.58 米内的候选点，再用里程计把最近各帧的点转换到当前机身坐标系，按实际转向计算带有余量的矩形机身扫过的区域。只有距离、缺少对应坐标时仍按整圈检查。曲线行走额外检查未来 0.6 秒的机身外廓、转弯和漂移余量。只有起点经现场确认的转身区域及实际穿过未知格的新鲜雷达射线可用于补足盲区。现场确认的区域固定在起点，实测障碍始终生效。
- 运控雷达与建图雷达分别复核前方近点。0.40 秒内只有一帧命中且能定位该点时，先停止并等待。必须等该点退出窗口，且两条处理路径各有至少两帧新观测证明前方通道可通过，才可继续前进。重复命中、缺少对应坐标或命中占据格时按受阻处理。扫掠检查会分别报告占据格与缺少射线的未知格，记录格坐标、原始值和相对机身的位置。
- 缺少方向回波、扫掠区缺少有效射线或等待复核单帧回波时，`GO2_WAIT_RETURN` 表示正在以零速等待。确认 SDK 停车和里程计连续静止后，只有新观测与新的 Nav2 指令通过检查才会出现 `GO2_RETURN_RESUMED`。2 秒内仍未恢复则本段按受阻处理，`coverage_stops` 记录这类停车次数。
- 测到实际障碍时先停车和取消当前目标。确认 SDK 停车、里程计静止且控制反馈完整后才重新选点。全程模式遇到较大的 SLAM 校正时，停车并等新地图后重规划。沿用上游的连续五次导航失败及连续 180 秒自由面积未增长超过 1 平方米的停止条件，报告局部结果。SDK 继续执行原有的站姿、电量、通信、急停和独占控制检查。

### 原地建图和自身回波对照

板载执行 `./bin/go2_echo_map.sh --seconds 25`。保持 GO2 静止。脚本在独立命名空间运行 SLAM，不调用运动接口。每次在 `datasets/go2_echo_*` 新建目录，写入 `GO2-echo-map.jpg` 和 `echo.npz`。出图需要 Pillow 和 Noto Sans CJK 字体，也可在工作站执行 `python3 -m scripts.go2.explore.echo_plot echo.npz map.jpg`。

程序用同时间戳的 `/utlidar/cloud` 和 `/utlidar/cloud_base` 中相同采样时刻、强度的公共射线求刚体变换。点对残差超过 1 毫米时跳过该帧。绿色表示处于建图高度带且命中机身外廓、已标定附件或关节模型的原始回波。`raw_envelope` 单独统计仅命中建图外廓的原始点。橙色表示以机身坐标原点为中心、水平半径 0.5 米内的其他原始回波。该半径只决定标注范围。原始雷达中可见、机载驱动已经剔除的点也能在图中看到。

`echo.npz` 的 `data` 保存原始导航栅格，`self_hits` 和 `uncertain` 分别保存绿色和橙色回波的逐格累计次数，三者共用原点及分辨率。同格可同时有多种回波。导航地图不读这两个标注层。`occupied_overlap` 统计绿色格与导航占据格的交集。灰蓝色为未观测区域。

小腿护罩按板载 GO2 URDF 的三段偏置圆柱和实际关节姿态过滤。若另装固定支架，可将 `GO2_ACCESSORY_FILE` 设为实测标定 YAML 的绝对路径。文件中 `frame_id` 填 `base_link`，`boxes` 列表中的每个部件填写 `min_xyz_m` 和 `max_xyz_m` 两组三维边界，单位米。用多个小包围盒贴合实物，避免包含旁边的空隙。未配置时不增加附件区域。短动作、机载雷达建图、已标定的 MID-360 和回波对照使用同一组边界。查看 `body_returns` 和 `accessory_returns` 可核对实际建图输入或运控输入的过滤计数。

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
- 地图分辨率为 5 cm。机载点云有递增的秒数偏移字段 `time` 时，根据配对里程计的平面速度和角速度做逐点运动补偿。记录全速 `scan` 和实际送入建图器的 `slam_scan`。平移和转向分别触发关键帧。仅合并已确认回波。静止时从 350 毫秒内至多 6 帧同姿态点云取最近回波，移动时对齐至多 4 帧并只补缺失束。原始扫描覆盖范围不足时用未知格扩展地图边界，保证机器人位姿在图内。
- 录制器检查前摄、配置的点云和 IMU、里程计、地图、地图位姿、生命周期及 TF。MID-360 支持 ROS PointCloud2、Livox CustomMsg 和 UDP。等待 rosbag2 完成订阅并开窗后才执行探索。初始化模式不能混用外部运控、移动触发和 `--duration`。
- 全程按 0.2 米间隔量化位姿。只在选点副本上补足已走轨迹周围 0.4 米和当前位姿周围 0.6 米内的未知格，并叠加最近 5 秒内全局代价图的致命障碍。前沿聚类至少 8 格，常规选点绕过已尝试前沿周围 1 米。复看要求至少 20 格。原图用于覆盖统计和近场核查。NavFn 使用 A* 并允许跨越静态地图的未知空隙。实际运动须通过实时净空检查。行为树每秒重规划两次。NavFn 无法产生路径时先用 Smac 2D 在同一张代价图上试算。两个规划器均失败或跟踪失败时，按原流程清理对应代价图并重试，外层恢复还提供双图清理及等待分支。Regulated Pure Pursuit 以 20 Hz 跟踪路径。配置见 `scripts/go2/explore/nav2.yaml` 和 `navigate.xml`。
- 控制器只向会话内的 `tracking_velocity` 发布。只有当前目标已获接收且控制发布者唯一时，监督进程才可将实时指令交给 SDK2。连续跟踪线速度上限 0.25 m/s，角速度上限 0.40 rad/s，禁止倒退和侧移。SDK2 工作进程拒绝超过 100 毫秒的控制包，开始接收指令后 180 毫秒内没有新包就停车，不重复旧速度。Nav2 在已发零速后进入恢复等待时，只能发送停车包，最长等待 3 秒。跟踪期间检查电量、姿态、关节、前摄新鲜度、里程计方向、机身漂移和 SDK 请求回执。全过程不接入公共 `/cmd_vel`，Nav2 故障时停止探索。
- `step_limit` 表示短测用完预算，`observe_only` 表示只观察。全程模式在事件中以 `step_limit=-1` 表示不按总步数停止。`no_frontiers` 和 `visited` 只说明当前地图中已无符合条件的候选。实际覆盖范围仍应结合地图和现场边界复核。
- 停止探索后在录制窗内请求位姿图序列化。rosbag2 刷盘后从窗内提取最后一张有效占据栅格，校验文件、动作和会话身份。地图以会话 ID 和 `map_ref.observed.generation` 区分。板端使用 Robonix 的 `MapLifecycle` 消息，缺少 IDL 的独立测试环境使用私有的 JSON 字符串话题。

### 起步、转向与建图恢复

全程模式的 `exploration_started` 事件含 `controller=standalone_explore` 和上游版本。上游的控制循环在 [vendor/controller.py](../scripts/go2/explore/vendor/controller.py) 中本地运行。它决定何时换目标、复看、分四段补扫或结束。每段导航都由 [mission.py](../scripts/go2/explore/mission.py) 核实 Nav2 返回值、SDK 停车回执、里程计变化和最新地图位姿。失败的前沿会进入本次任务的已尝试列表，定位变化引起的重规划不会把目标记成不可达。

若目标已在 Nav2 的 12 厘米位置容差内，控制器可能只会调整朝向。GO2 优先选择进入容差范围前还需平移至少 4 厘米的目标。仅在当轮选点时暂缓近处目标，找不到其他候选时仍可观察原目标。

初始化静态观察和全程模式在没有外部前摄发布者时，使用私有的 `front/image_raw/compressed` 传输板载原始 JPEG。录制和导航订阅同一帧，保留采集时间和原图分辨率。控制器只解码灰度预览，时间超过 1 秒的旧帧不能刷新控制心跳。外部原始图像话题和短步模式保持原有格式。

全程探索时发生前摄断流，先结束速度跟踪、确认 SDK 停车和 Nav2 目标终止。只在已经静止时等待摄像头恢复。看到 `GO2_CAMERA_WAIT` 后，10 秒内须收到 4 帧连续新图像，且运动发布者不变。恢复后出现 `GO2_CAMERA_RESUMED`，控制器按最新地图重新规划。专用 JPEG 桥断开或连续 3 秒没有有效图像时，录制器可重新启动自己的相机进程，日志为 `GO2_CAMERA_RESTART`。外部相机由其原发布者管理。断流期间不补帧。

移动探索原包额外订阅私有的 `plan` 、`tracking_velocity` 和 `spin_velocity`。每段停车后，`navigation_commands.jsonl` 保存 Nav2 原始速度、限幅后速度、加速度调整结果和交给运控工作进程的速度。每项均为线速度和角速度，单位为 m/s 与 rad/s。`nav2=null` 表示恢复期间的停车包，`worker=null` 表示发送未完成。实机移动仍需对照里程计和控制回执。

启动每段底盘控制前，先用 Nav2 的 `ComputePathToPose` 试算前沿路径。贪心目标无路可走时，尝试用上游 MRTSP 按路径代价重选，事件中记录 `selection_strategy=mrtsp` 和暂缓的路径数 `deferred_paths`。有路径时，按当前跟踪器的前视距离和转向阈值估算起转时机身角点扫过的占据格，优先选择能转入的路径。`deferred_turns` 记录因起转空间而暂缓的候选数量。没有更好路径时仍保留首条可达路径。试算不发送速度，不计入导航失败次数。试算暂不可用或没有备选时，保留原目标供 `NavigateToPose` 实时规划。

Nav2 在代价较高的通道、转弯和接近目标时采用 0.12 m/s 与请求上限中的较小值作为最低调速参数，期望速度取本次请求上限。桥接层按 0.30 m/s² 限制前进升速。碰撞预测使用调速后的速度，停车和原地转向时线速度为零。SDK 桥只限幅，不放大 Nav2 指令。连续下发前进指令时，如果累计期望前进 10 厘米而实际向前不足 1 厘米，程序请求停车并返回选点循环。这个检查独立于短时漂移检查，避免静止时持续空发指令。停止或转为原地旋转会重置起步统计。

跟踪期间里程计报告线速超过 0.30 m/s 或角速绝对值超过 0.55 rad/s 时立即停车。确认停车后，用传感器时间核对峰值前后各一个控制周期的位姿与速度。持续异常、样本不足或位移不符时退出。短时尖峰通过复核时记录 `GO2_ODOM_PEAK_STOPPED`。跟踪端的里程计接收队列保留最近 8 帧。已确认孤立峰值且有实际进展时重新规划或按剩余角度续转。未证实停车、持续异常或采样不足时禁止重试。

原包的 `navigation_commands.jsonl` 中，`feedback` 给出下发前的里程计时间、点云时间、位姿、速度和上一条命令，`hold` 记录零速等待原因。异常时查看 `exploration_finished` 的 `reason`、`error_type` 和 `error_location`。

发车准备时若已静止但控制端点云落后，`WAIT_CLOUD` 表示正在处理积压回调。最多等待 400 毫秒，只有更新且符合原有 250 毫秒时限的点云才能触发 `CLOUD_RESUMED`。运动中点云过期时立即停止该段。

地图过期时，跟踪过程先退出速度流、确认停车并取消未完成目标。静止状态下出现 `GO2_SLAM_WAIT` 时，程序继续接收传感器数据，最多等待 4 秒。只有收到等待开始后的新 SLAM 匹配及对应栅格才报告 `GO2_SLAM_RESUMED` 并重新选点。恢复次数写在 `map_saved.map_recoveries`。持续失去输入、停车未确认、建图进程退出或取消请求仍会中止任务。

Nav2 以 20 Hz 跟踪。原地转向时，控制器可从静止请求 0.22 rad/s，桥接进程按上一次已发送的指令以 0.8 rad/s² 逐步升速。遇到减速、停车或反向请求，优先遵守新的速度和方向。曲线跟踪保留原曲率。每段的 `navigation_leg` 记录指令峰值、最大平移和偏航变化，便于查明底盘是否响应。

### 二维建图如何处理自身回波和不稳定点

同一会话保留三路栅格。私有 `map` 是 SLAM 原图。`occupancy` 是覆盖机身轨迹的观测图，扩边只添加未知格，用于归档、已探索面积和后方观测统计。`navigation_grid` 是导航副本，供 Explore 选点、Nav2 全局及局部静态层、扫掠检查和起步判断使用。

在每张观测图上，若某个占据格的上下左右及四个对角方向都没有占据邻居，就把该格在导航副本的静态代价设为零。地图边缘只检查界内邻居。所有格子在同一张输入上判定一次，保留斜向相连的点、连续墙体和原有未知格。这个判断不再等待两帧射线穿过，后续帧出现相邻占据时会恢复阻挡。保存事件中的 `isolated_candidates` 和 `isolated_cleared` 为跨帧累计格次。

孤立只描述二维邻接关系。单格也可能来自细杆或桌腿，所以 Nav2 的实时障碍层仍直接接收 `scan`，近场点云检查保持独立。保存的 `map/grid.bin` 与 `map/occupancy.pgm` 保留观测值。重载静态地图用于导航时，应在导航副本上应用同一规则。

导出版本 2 使用 `free_thresh=0.10`、`occupied_thresh=0.65`。灰度 254、205、0 对应空闲、未知、占据。旧版 `free_thresh=0.25` 会将灰度 205 解读为空闲。旧档校验继续使用录制时的文件和散列，重载前另存修正版 YAML，保留历史文件。

机身坐标系中的二维雷达最小投影距离为 0.10 米，应用于实时扫描与建图扫描。该值只控制测距输入，机身外形和运动制动距离单独计算。

以下规则只影响送入 `slam_toolbox` 的 `slam_scan`。Nav2 实时 `scan`、近场检查和原始录制沿用原有输入。已有地图中的占据格不会被批量擦除。

- **识别机身范围内的回波时**，对机载雷达及已对齐的 MID-360，额外按采样时的 `base_link` 坐标判断机身外廓，前后各 40 厘米、左右各 25 厘米、高度在 −21 到 12 厘米之间。该范围不含导航膨胀余量。侧方 26 厘米的障碍和机身上方物体仍可入图。额外被挡住的最近射线计入 `map_saved.map_self_hits`。
- **跨帧确认时**，将当前有效落点转换到 `odom` 平面。最近 3 秒内至多 48 帧原始观测中，至少有另一帧在相同位置附近命中，当前点才可入图。容差为 `hypot(0.05, r × 2π / 720)` 米，兼顾栅格大小和距离 `r` 处的角分辨率。同帧相邻射线和合并后的关键帧不能互相佐证。有效扫描间隔超过 350 毫秒时清空历史。
- **遇到机身外廓或尚未确认的最近点时**，该束当帧不更新栅格，禁止用更远的缓存点穿透遮挡。整帧无有效点时跳过这次建图发布。`map_saved.unconfirmed_map_hits` 统计暂缓入图的次数，包括真实物体首次被看到的回波。稀疏远处区域可能需要更多扫描才能覆盖。

## 文件和验收

将示例中的 007 换成刚完成的会话编号。在已加载 ROS 2 Humble 和相应自定义消息的终端运行。

```bash
source /opt/ros/humble/setup.bash
python3 scripts/assemble_dataset.py -s 007
python3 scripts/validate_go2_dataset.py datasets/lab_01/session_007 --decode-media
```

全程 Nav2 数据集交付时，使用 `python3 scripts/validate_go2_dataset.py datasets/lab_01/session_007 --require-complete-exploration`。该检查会解码媒体并复核持续位移、到达前沿和探索终态。普通校验的 `ok` 只说明数据和事件记录符合对应的会话状态，局部录制也能通过。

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

检查 `recording_status=complete`、`init_map.status=PASS`、`steps`、`reason`、`map_snapshot.known_cells` 和每路计数。校验器会核对 5 个地图文件的 SHA-256、轨迹时间范围、动作顺序与停车回执。全程模式还会比对各段里程计位移及转角，并用停车后的 `map_pose.csv` 核实到达目标。建图校验默认执行 10 米检查。普通非建图采集的 `--require-motion` 仍以 4 cm 做起步检查。定步短测可通过转向补图，需同时核对 `delta_xy_m_yaw_rad` 和转向的视觉事件。

## 迁移范围和离线复现

移植来源为 [Robonix Explore 的 controller、frontier、strategies 和 map_opt](https://github.com/syswonder/skill-explore-rbnx/tree/e30faa7fd850a4b03dcc9ec8b6d7f2cca801ff70)，保留[上游许可证](../scripts/go2/explore/vendor/LICENSE)。地图和代价地图直接读取本地 ROS 2 消息。导航动作、状态和取消由私有 Nav2 处理。传感器驱动、Unitree 消息、SDK2 与机型配置沿用板上已安装的文件，默认路径为 `~/.local/share/robonix-console/deployments/default`，可通过 `GO2_DEPLOY_DIR` 指定。不要求在后台运行该平台。当前流程负责几何探索和数据集归档，不包含语义识别或 Console 地图注册。原有外部服务模式仍可通过 `./bin/record_session.sh --platform go2 --session-type exploration --map NAME` 使用。

运行环境为 ROS 2 Humble、Cyclone DDS、slam_toolbox、message_filters、NumPy、OpenCV、PyYAML 及已有 GO2 采集组件。实动还需要板载 SDK2 和 ROS 域 0。工作站上使用带 ROS 2 Humble、slam_toolbox 和 Nav2 的本地镜像，默认 `robonix-mapping:latest`。可用 `GO2_TEST_IMAGE` 改名。

```bash
./tests/run_go2_init_map.sh
./tests/run_go2_ros.sh
```

测试容器只含回环网卡，不挂载实机 SDK 工作进程。第一套用合成房间和真实 SLAM 验证转向补图、数据集导出、地图损坏、点云中断、取消及预检。完整命令用例只在隔离的临时副本里替换预检和底盘接口，真实 Nav2 的速度驱动模拟传感器。另测近场否决取消、动态障碍绕行、两道 0.84 米或 1 米门的连续穿越、原地补扫、标定点云和旧图续建。模拟导出目录标注 `SIMULATION_ONLY.txt`。第二套回归普通 ROS 和 UDP 双雷达录制。测试输出的临时目录保留样本和日志，模拟结果不代表实机已经验证。
