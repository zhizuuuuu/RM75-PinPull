# RM75 拔销研究

**新加入项目，请先跑一次离线演练，再读 [项目交接与下一项开发任务](../HANDOFF.md)。** 当前先做[人工辅助首抓采集](../codes/front_capture/README.md)，由本人看腕图选择何时接手。已有合成数据上的训练与交接演练，尚未完成真机 RL 训练。

## 方法与采集

- **[方法详解 v3](../方法路线/接触关系信念_方法详解_v3.html)** · [真机执行流程](../方法路线/接触关系信念_真机执行流程_v3.svg) · [数据训练流程](../方法路线/接触关系信念_数据训练流程_v3.svg)。下载仓库后，用浏览器打开 HTML 即可查看交互图和内嵌照片。页面中指向实验原件、项目记忆及旧版文档的链接仅在实验机上可用。
- **[人工辅助首抓采集](../codes/front_capture/README.md)** 可先离线演练。本人看腕图决定何时接手，逐步选择修正动作。首次抓取后结束。现场运动仍待验收。

## 从空电脑开始

以下命令在 Ubuntu 22.04、Python 3.10、x86-64 CPU 环境验证。Windows 可以用 Ubuntu 22.04 的 WSL 2 终端。第一次安装需要网络，无需 NVIDIA 显卡、机械臂、相机、模型权重或云端账号。

```bash
sudo apt update
sudo apt install -y git python3.10 python3.10-venv patch
git clone https://github.com/zhizuuuuu/RM75-PinPull.git
cd RM75-PinPull
bash tools/setup_offline.sh
```

如果已经下载仓库，请在项目根目录执行最后一行。脚本创建独立的 `.venv-rm75`，安装 CPU 依赖，检查 SFT 源码与四条任务指令，运行离线测试和合成演练。它使用临时目录和禁用现场确认的示例配置，不会连接硬件、请求云端推理或改写现场配置。

### 看到什么说明跑通了

| 检查项 | 这版的预期结果 |
| --- | --- |
| 离线测试 | 5 组共 324 项，含 50 项人工辅助采集测试。缺少旧回放样例或可选依赖的项目会标为跳过 |
| 第一次拟合与更新 | `pilot.total_steps` 为 3，`update.total_steps` 为 6，单位是合成转移 |
| 中断处理 | `excluded.submitted` 为 7，`excluded.accepted` 为 0 |
| 闭爪后交接 | `posterior` 包含一次模拟的 `advance` |
| 运行边界 | `synthetic` 为真，`hardware` 为假，`field_episodes` 为 0 |

### 保存记录，再独立复核

```bash
source .venv-rm75/bin/activate
python tools/demo_rl.py --out .local/demo1
python tools/demo_rl.py --replay .local/demo1
```

先读 `.local/demo1/summary.json`，再看 `run/ok/` 的前段记录和 `run/coupled/` 的交接过程。再次生成请换新目录名，避免覆盖前一次结果。改代码后可以用 `python tools/check_offline.py` 重新做离线检查，或用 `python tools/demo_rl.py` 临时演练。

## 当前主线

打开 [RM75.code-workspace](../RM75.code-workspace) 可以按采集与训练、推理部署、SFT 源码三个部分浏览。冻结的 π0.5 负责粗接近。第一阶段用腕部彩色与深度信息研究局部对准和闭爪时机。第二阶段研究抓取后如何选择继续拔、重抓或先检查。

| 要看什么 | 从哪里开始 |
| --- | --- |
| 近区对准、局部动作与训练 | [前段策略](../codes/pinexp/v3/front.py)、[训练入口](../codes/pinexp/v3/__main__.py)、[运行流程](../codes/pinexp/v3/flow.py) |
| 真实动作记录与闭爪交接 | [动作记录](../codes/pinexp/rl_bridge/)、[控制交接](../codes/pinexp/v3/field_handoff.py)、[接触后决策](../codes/pinexp/v3/contact.py) |
| 第一阶段人工辅助首抓 | [入口和使用说明](../codes/front_capture/README.md)、[交接与手动选择](../codes/front_capture/controller.py)、[试次回读](../codes/front_capture/review.py) |
| 示教器同步采集 | [示教器界面](../codes/pendant_capture/observer.py)、[腕部深度与三路彩色采集](../codes/rgbd_capture/)、[遥操作反馈](../codes/teleop_capture/) |
| SFT 预检和推理 | [客户端](../pi05_deploy/run_client.py)、[推理服务](../pi05_deploy/cloud/serve_pi05.py) |
| 13.5 万步训练源码快照 | [RM75 训练](../rm75_pi05_final_135000_20261215/files/code/rm75/)、[OpenPI](../rm75_pi05_final_135000_20261215/files/code/openpi/)、[训练配置](../rm75_pi05_final_135000_20261215/files/config/) |

示教器录制由操作者标记开始。示教数据与自主策略生成的回合分开管理。为兼容当前采集界面，`jog_capture_v2` 只保留它依赖的三个模块。旧版试次启动器、五条示教专项训练和实验档案留在实验机。

## SFT 源码与真实设备

需要检查 SFT 训练目录时，在上面的虚拟环境中运行 `python tools/prepare_sft.py --out .local/sft`。它从 135000 步快照恢复 `scripts`、`openpi`、`configs` 和训练归一化文件，检查任务指令是否一致。目标目录必须尚未存在。这个步骤不启动训练或服务。

- **离线开发** 使用根目录的 [依赖清单](../requirements-offline.txt) 和 CPU 版 PyTorch，在普通电脑即可完成。
- **训练与推理** 需要另建 Python 3.11 的 OpenPI 环境，参考 [训练依赖](../rm75_pi05_final_135000_20261215/files/code/openpi/pyproject.toml) 和同目录的 `uv.lock`。训练数据、基座、完整检查点、分词器、云端环境脚本及真实预热观测需由项目负责人另行提供。推理时应使用检查点原带的归一化文件。生成回放样例需要 FFmpeg 和显式指定的 `--dataset-root`。
- **现场采集** 依赖 Windows 客户端、厂商 SDK、已核验的相机与设备绑定、现场标定及实验档案。公开仓库只包含 [示例配置](../pi05_deploy/configs/deployment.json.example)。历史现场回放和设备验收不能通过上述离线测试替代。

## 合作开发

第一次运行成功后，阅读 [HANDOFF.md](../HANDOFF.md) 中的接口说明。在自己的分支上修改代码，测试后发起 Pull Request。获得仓库写权限后，例如可以这样建立工作分支。

```bash
git switch main
git pull --ff-only
git switch -c feature/target-availability
```

提交前用 `git status` 和 `git diff --cached --stat` 核对范围。这里是公开仓库，禁止提交密钥、真实 `deployment.json`、腕相机编号、录像、训练权重或现场日志。实验结果可以留在已忽略的 `.local/` 下。根目录的 `.gitignore` 仅放行指定目录，新加顶层源码时请检查是否纳入版本控制。
