# GeoGrasp · SO-101 RUA

**[启动指南](启动指南.md)** · [标定与预览](tools/README.md) · [运行记录](diagnostics/astra_runs/) · [历史归档](archive/README.md)

本项目研究 Robot Use Agent（RUA）。用户用自然语言描述目标，Astra 根据现场画面和末端反馈逐步操控 SO-101。项目保留 GeoGrasp 目录名，现有命令和标定路径继续有效。

## 一轮任务怎样执行

1. Astra 先用 `ground` 看现场。需要三维坐标时，用自然语言指定物体或可见部位。所有查询都由同一视觉后端处理，双目通过对应点求三维坐标。
2. 每轮调用一个原语。用 `move_pose` 重新定位目标并加上偏移，用 `move_delta` 从当前位置微调，用 `set_gripper` 设置开度。
3. 本地控制器仅执行当前原语并回传实测结果与新画面。抓取位置、姿态、开度和释放时机由模型决定。模型判断是否夹住，决定继续、重试或忽略普通错误。
4. 模型用 `finish` 报告完成或受阻。完成状态是模型的判断，实机效果需要结合现场核对。

## 从哪里看代码

| 模块 | 入口 |
|---|---|
| 对话、图像历史与逐步决策 | [qwen_brain.py](scripts/qwen_brain.py) 是共享入口，`--astra` 选择 [Astra](scripts/astra.py) |
| 五原语定义与执行 | [robot_server.py](scripts/robot_server.py) |
| 双目定位与场景更新 | [world_view.py](scripts/world_view.py) · [scene_manager.py](scripts/scene_manager.py) |
| 运动规划、执行与监督 | [motion_planning.py](scripts/motion_planning.py) · [live_backend.py](scripts/live_backend.py) · [motion_observer.py](scripts/motion_observer.py) |

## 目录

- [tools/](tools/README.md) 收纳标定、关节检查、运动学回放和 MuJoCo 预览入口。标定参数在 [calibration/](calibration/)，标定板在 [boards/](boards/)。
- [diagnostics/](diagnostics/) 保存运行记录、标定采样和回放数据。Astra 每次会话的记录为 `astra_runs/<会话>/brain_episodes.jsonl`。
- [sim/](sim/) 保存 MuJoCo 预览场景。[tests/](tests/) 包含离线回归用例，部分旧用例仍按早期接口编写。
- [archive/](archive/README.md) 保留已退出主流程的实验、脚本和交接材料。

## 提交前密钥检查

本机已启用 [Gitleaks 提交钩子](.githooks/pre-commit)。在新的 Windows x64 克隆中，从仓库根目录运行一次 `./tools/setup-gitleaks.ps1`。安装脚本会校验下载文件的 SHA-256，仅修改本仓库的 Git 设置。

提交前自动扫描已暂存的改动。也可用 `git hook run pre-commit` 手动检查。发现疑似密钥时，移除明文并重新暂存。真实凭据继续由 CC Switch 管理。本地标定、运行日志和归档默认不提交。
