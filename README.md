# 第 13 题 · 三帧视频超分辨率

**要发文件，打开 [A 数据交接发布页](https://github.com/tompiper625/dlcv-video-super-resolution/releases/tag/v1.0-a-data)。要做 A 的数据工作，打开 [A 的数据手册](02_A数据/README.md)。要查研究方案或课程要求，打开 [项目资料](01_项目资料/)。**

## 发给队友

| 收件人 | 下载什么 | 对方拿到后怎么用 |
|---|---|---|
| **B · 统一训练** | [完整交接包 · 约 84 MB](https://github.com/tompiper625/dlcv-video-super-resolution/releases/download/v1.0-a-data/vsr_A-data.zip) 和 [REDS 原始帧包 · 约 4.27 GB](https://huggingface.co/datasets/snah/REDS/resolve/main/val_sharp.zip) | 解压交接包，按包内 README 第 1 节装原帧、验收数据，开始 CPU 联调。若直接使用 Git 仓库，把原始帧包下载到 `03_队友交接/`，再按数据手册第 5 节解压。 |
| **C · 改进与评估** | [完整交接包 · 约 84 MB](https://github.com/tompiper625/dlcv-video-super-resolution/releases/download/v1.0-a-data/vsr_A-data.zip) | 包内已有两条联调样例和 600 组受控样本，可直接检查对齐、掩码和区域指标。 |

[早期联调包](03_队友交接/早期联调/vsr_A-data_trial.zip)只包含读取代码、说明和两条栏杆样例，保留供回看。

## 按用途找文件

| 要查什么 | 文件与来历 |
|---|---|
| 评分、提交物与分工 | [课程说明 PDF](<01_项目资料/DLCV Project Overview.pdf>) 由课程提供。[项目总指南](01_项目资料/第13题-视频超分辨率-项目总指南.md) 是小组商定的研究方案，包含假设、B0–B4 定义和验收口径。 |
| REDS 从哪里来 | [数据集论文](01_项目资料/REDS-NTIRE-2019.pdf)介绍原始视频及获取方式。原始 ZIP 和解压后的 3,000 张清晰帧由各成员按需准备。[REDS 作者下载页](https://seungjunnah.github.io/Datasets/reds.html) |
| 早期实验怎么做 | [CPU 预实验脚本](01_项目资料/vsr_pilot/run_pilot.py)用合成位移、遮挡和线性模型做对照。[480 行结果](01_项目资料/vsr_pilot/results.csv)由该脚本运行得到。总指南里的预实验命令在 `01_项目资料/` 目录执行。 |
| A 的源码和数据 | [数据手册](02_A数据/README.md)逐项说明文件来源、读取方式和重建命令。[受控原图](02_A数据/data/heldout/)存另外 46 张受控测试底图，[清单](02_A数据/manifests/)记录训练、验证和测试划分，[受控测试集](02_A数据/controlled/)存储位移与遮挡实验样本。 |
| A 的录制与验收 | [高清汇报图](02_A数据/a_data_figure.png)由实际样本生成，讲稿在数据手册第 6 节。[验收结果](02_A数据/verification.json)由数据检查脚本生成。 |

## 实验进度

| 数据 | 已完成 | 计数口径 |
|---|---|---|
| 自然视频 | 22 个训练、4 个验证、4 个测试片段，各有 2,156、392、392 个三帧窗口 | 整段划分，每段 98 个窗口。评估按视频汇总。 |
| 受控测试 | 50 张底图 × 4 档位移 × 3 档遮挡，共 600 组 | 一段视频取一张底图，按底图做配对比较。其中 4 段也用于自然视频测试，另外 46 段专供受控测试。 |
| 联调样例 | 同一张合成栏杆图生成 2 组已知位移的输入 | 一组无遮挡，一组只遮挡前帧，用来核对实现。 |

A 的公开与受控数据已交付，自摄视频暂缓。B 接下来在 CPU 上搭好训练入口，接入 C 的光流对齐、置信度加权和评估模块。联调通过后，由 B 一次租卡跑完正式实验，C 根据导出的预测和指标制作热力图与失败案例。
