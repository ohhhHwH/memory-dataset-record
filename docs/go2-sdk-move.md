# GO2 板载短动作和录制

适用于这台 GO2 的 Jetson、ROS 2 Humble 和板载 Console 默认部署。工作站通过 Wi-Fi SSH 登录，速度控制在本机执行，使用内网接口 enP8p1s0。无需手柄操纵行走，保留官方急停。先让机器站稳、拔除外接线，确认脚下、侧后方无人员、台阶或障碍。低处、透明物体及后方盲区需要现场检查。不要和导航或其他运动客户端并行运行。

## 只做检查

```bash
cd ~/memory-dataset-record
./bin/go2_move.sh build
./bin/go2_move.sh check --camera
./bin/go2_move.sh turn-pair --camera
```

首次或原生程序变更后运行 build。check 不调用 SportClient，返回姿态、回波、相机帧率和静止画面漂移。检查通过仅表明数据可读，仍要看 control_clearance.issues。运动命令省略 --confirm-clear 时仅预览，stop 除外。

近场检查和 Explore 使用[相同的机身、腿部和近地回波过滤规则](go2-init-map.md#自身回波和近场保护)。查看 `control_status.leg_returns` 和 `control_status.floor_pairs` 可区分腿部命中和近地异常点。修改过滤参数后应同时复核可通行区域和真实近障碍。

### 2026-12-16 板载验证

在 Jetson 上只读采集三段静止点云，共 739 帧。前摄右侧可见垃圾桶和椅子。点云中有一簇稳定回波位于机身前方约 0.67 米、右侧约 0.21 米。静止采样未命中躯干或腿部模型。另用板上 `session_006` 的 1,593 帧实机运动录包复现第 8 步停车。该点坐标为 `(0.682, 0.048, -0.204)` 米，强度为 170，旧版强度上限使它漏过滤。反向扫描在下方测得 7 个地面点，在更远处测得 8 个地面点，两处高度中位数相差约 9 毫米。

每段略过前 10 帧以排除启动影响，随后每帧按最近 0.4 秒、至多 8 帧计算一次前进和原地转向保护。相邻窗口会重叠。

| 数据与版本 | 检查窗口 | 前方近障碍 | 前方无回波 | 转向近障碍 |
| --- | ---: | ---: | ---: | ---: |
| 006 旧版，已开启 `--flat-floor` | 1,583 | 49 | 27 | 0 |
| 006 修复版，默认配置 | 1,583 | 0 | 0 | 0 |
| 三段有实物的静止采样，修复版 | 709 | 709 | 0 | 0 |

这些数字表示保护条件触发的窗口数。006 缺少关节反馈，逐点腿部匹配另用合成关节轨迹测试。现场保持静止，未下发行走或转向指令。

## 现场操作

确认现场净空和急停就绪后，按需单独执行一项。下面两个示例都会使实机运动。

```bash
./bin/go2_move.sh turn-pair --camera --confirm-clear
```

```bash
./bin/go2_move.sh round-trip --camera --confirm-clear
```

| 命令 | 含义 | 默认每段 |
| --- | --- | --- |
| forward / backward | 前进 / 后退 | 0.10 m/s × 0.8 s |
| left / right | 左 / 右平移 | 0.10 m/s × 0.8 s |
| turn-left / turn-right | 向左 / 向右转 | 0.25 rad/s × 0.8 s |
| round-trip / turn-pair | 先前进再后退 / 先左转再右转 | 第二段以首段实测量为上限目标，先停稳再换向 |
| stop | 请求当前程序停止。程序空闲且未被其他控制器占用时直接调用 StopMove | 不发送 Move |

--speed 传正值。--seconds 单段 0.2 至 1.5 秒。平移速度上限 0.12 m/s，角速度上限 0.25 rad/s。单段名义距离不超过 0.10 m，名义角度不超过 0.25 rad。实际动作有延迟、重心变化和停车余量。往返不保证精确回到原位。遇险直接用官方急停，不要等待 SSH。

## 动作与录制同步

```bash
./bin/record_session.sh --platform go2 --probe
```

现场条件满足后，下列命令会触发一次左右转，并自动结束录制。

```bash
./bin/record_session.sh --platform go2 --sdk-action turn-pair --confirm-clear --no-scene-snapshot
```

只支持前摄、capture、域 0。默认采集双雷达。普通录制仍保持被动，--wait-for-motion 由平移触发，不用于原地转向。动作录制先等待 rosbag2 完成订阅，再启动独立控制进程，录制到动作校验结束。整个窗口包含预检、步态切换、停车和视觉核验，因此时长可变。不得再传 --duration。控制失败或缺少回执时，保留原包，标记 incomplete。

- 原始控制事件写入 raw/session_XXX/control_events.jsonl。recording_events.jsonl 会附加 session_id。timestamp_ns 使用 Jetson 系统时钟，可按录制窗与 bag 接收时间对齐。monotonic_ns 用于本机测时。
- 运动开始事件给出目标与速度。停车事件包含分段机身坐标位移、偏航弧度、四膝关节摆幅和停车回执。视觉事件给出缩小画面上的背景水平偏移和内点数。独立控制可用 --events-out 指定不存在的日志文件，用 --frames-out 指定新目录保存灰度帧。默认不单独保存图像。
- 导出可用 python3 scripts/assemble_dataset.py -s XXX。对导出目录运行 python3 scripts/validate_go2_dataset.py 路径 --decode-media。验证器会比对动作顺序、时间、停车和转向证据。--require-round-trip 专用于旧版 3 秒固定窗口。

## 控制与感知

原生进程使用 [Unitree SDK2 SportClient](https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/robot/go2/sport/sport_client.hpp)，不直接控制关节。与板载 Robonix 共用独占锁，开头检查 StopMove 回执。默认每段请求 ClassicWalk(true)，静止并通过传感器检查后以约 22 Hz 发 Move，结束或失联请求 StopMove。不会自动站起或强制切换手柄。--no-classic-walk 保持当前步态，仅供对照。

- scripts/go2/drive.py 处理 CLI、运行环境和设备资源。scripts/go2/control/ 下的 guard、state、session 分别处理动作规划与限幅、传感器反馈和动作顺序。
- camera 独立运行时读取本机 JPEG，录制时复用 /camera/color/image_raw。vision 在停车后跟踪背景角点，并用双向光流与 RANSAC 筛除不一致轨迹。整幅画面拟合不足时，要求至少六个图像分区方向一致且至少 90% 的有效轨迹支持该方向。向左转时背景通常右移。视觉不明确或方向相反会中断配对转向。单目背景位移不能直接换算成平移距离。
- scripts/go2/record_control.py 负责录制子进程联动。sdk/go2/ 包含 CMake 和官方 SDK2 工作进程。控制进程中断、超过 180 ms 未收后续心跳、传感器异常或接管均进入停车流程，最终还要观察静止反馈。

本机转向保护半径为 0.58 m，从 base_link 原点测量。底盘配置半长 0.40 m、半宽 0.25 m，两个轴各外扩 0.05 m，角点半径约 0.541 m。加上 0.035 m 转向平移限值后，向上取整到厘米。这个阈值只用于本机短动作。实际制动延迟、地形和盲区仍需在现场考虑。直行、倒退保持 0.72 m，横移保持 0.56 m。点云出现在保护区内时会停止，不会自动重试。
