# A 的数据交接手册 · 三帧 2× 视频超分辨率

**B 从第 1 节装数据，C 从第 2 节读样例。** 交接包含三种材料：用于训练和自然视频测试的真实三帧、用于核对程序的两条栏杆样例，以及用于回答研究问题的 600 组受控测试样本。录制展示用[数据图](a_data_figure.png)和第 6 节讲稿。自摄视频暂缓。

## 1. 收到 ZIP 后怎么开工

命令都在含本 README 的目录执行。代码使用 Python 3.10+、NumPy 和 Pillow（9.1+）；本次生成和验收使用 Python 3.14.6、NumPy 2.4.6、Pillow 12.3.0。已有训练环境可以直接用。

**B 安装自然视频数据。** 解压 `vsr_A-data.zip`，把另传的 `val_sharp.zip` 放入 `downloads/`（没有这个文件夹就新建）。原包和解压后帧各约 4.3 GB。收到原始 ZIP 后，运行：

```bash
python prepare_data.py unpack-reds --archive downloads/val_sharp.zip --out data/reds/val_sharp
python verify_data.py --expect-sources 50
```

首条命令把原归档中的 `val/val_sharp/编号/帧号.png` 映射为 `data/reds/val_sharp/编号/帧号.png`，并核对文件。已有规范目录时可直接运行验收。训练清单已随包交付。若需重新取得原包，可从作者下载；本地原包的 SHA-256 为 `53f6ce4791ed3cfca747ff8982ba29b6e8b7cc1927eed742458f45ed93a1a279`，与发布页相同。[官方原包及哈希](https://huggingface.co/datasets/snah/REDS/blob/main/val_sharp.zip)

**C 检查样例和受控数据。** 只解压交接包就可以运行下面两条命令。第一条查已知位移和单侧遮挡，第二条查所有受控条件和现有底图。单独收小包时，4 个来自 `val_sharp` 的原始整帧要等 B 的大包解压后才能做来源哈希复核；对应的中心目标和全部 600 组样本已经随包交付。

```bash
python verify_data.py --only fixture
python verify_data.py --only controlled --expect-sources 50
```

## 2. 一段代码读三种数据

下列代码可在本目录运行。清单每行是一条 JSON。真实数据的文件路径相对于原始帧目录，受控数据和联调样例的路径各自相对于清单所在目录。先按 `split` 过滤，再构造数据加载器。

```python
import json
from pathlib import Path
from prepare_data import load_sample

def first_sample(manifest, root, split):
    with Path(manifest).open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["meta"]["split"] == split:
                return load_sample(Path(root), record)
    raise ValueError(f"Missing split {split}")

fixture = first_sample("examples/manifest.jsonl", "examples", "fixture")
controlled = first_sample("controlled/manifest.jsonl", "controlled", "test")
samples = [fixture, controlled]
if Path("data/reds/val_sharp").is_dir():
    samples.append(first_sample("manifests/reds/manifest.jsonl", "data/reds/val_sharp", "train"))
for sample in samples:
    print(sample["meta"]["sample_id"], sample["lr"].shape, sample["hr_center"].shape)
```

| 数据 | `lr` · 前、中、后 | `hr_center` · 中心时刻 | `occlusion_mask` |
|---|---|---|---|
| 栏杆联调 | `[3,3,64,64]` | `[3,128,128]` | `[2,128,128]` |
| 受控测试 | `[3,3,80,80]` | `[3,160,160]` | `[2,160,160]` |
| REDS 自然三帧 | `[3,3,360,640]` | `[3,720,1280]` | 无人工遮挡标注，返回字典中无此键 |

图像都是 RGB、`float32`、范围 `[0,1]`。单样本低清维度依次为时间、通道、高、宽。B 若裁训练块，三帧使用相同的低清坐标，高清中心使用两倍坐标。C 得到的掩码为布尔数组，顺序为前、后，坐标系为高清中心帧。光流与置信度从低清帧估计；真值掩码只用于评估或单列的诊断实验。

## 3. 数据怎么得到，能回答什么

**自然视频窗口。** REDS 作者发布的 `val_sharp` 有 30 段视频，每段 100 张清晰连续帧。我们按片段固定划分，种子为 13。连续帧 0/1/2 的目标是第 1 帧，1/2/3 的目标是第 2 帧，每段得到 98 个窗口。读取时对三张原图分别用 Pillow 双三次抗混叠缩小 2 倍，目标保留高清中心帧。落盘清单为训练 22 段/2,156 窗口，验证 4 段/392 窗口，测试 4 段/392 窗口。公开数据评测按片段汇总，采用本项目的划分与 2× 退化设置。[REDS 作者页及许可](https://seungjunnah.github.io/Datasets/reds.html)

**受控测试底图。** 取本项目测试片段 `008、009、021、027` 各一张 `00000050.png`；另从 REDS 官方 `train_sharp` 的编号 030–239 之间等距选 46 个不同片段，也各取 `00000050.png`。这 46 段在本项目中专供受控测试。脚本从固定版本归档按字节范围取出所需 PNG，46 张原图合计 66,118,577 字节。每张底图可按来源清单查回官方归档、片段与帧号。独立来源按 REDS 的片段 ID 统计，同一底图的 12 组条件做配对分析。

**同一底图的 12 个条件。** 从原始 `1280×720` 图中心裁一块 `160×160` 作为共同目标。每个来源固定一个运动方向，25 个水平、25 个垂直。移动邻帧裁剪窗 0、3、7、15 个高清像素，对应 0、1.5、3.5、7.5 个低清像素，两邻帧方向相反。只在邻帧画遮挡物，再降采样成 `80×80`。同一底图的中心、运动轴固定，同一遮挡档的掩码位置和条纹纹理跨位移复用。得到 **50 张底图 × 4 档位移 × 3 档遮挡 = 600 组**。这种构造检验平移和局部遮挡，结论限于这两类变化。

**C 计算区域误差。** 各条件统一取高清中心的 `[20,20,140,140)`，共 14,400 个有效像素。档位按前后遮挡掩码的并集占有效区比例定义。只被一帧挡住用 XOR，两帧都挡用 AND，均可见取并集的补集。分区域 MAE 只在相应有效像素上算；空区域记 `NA`，并记录像素数。下表可用来查实现。

| 遮挡档位 | 并集像素 | 只被一个邻帧挡住 | 两个邻帧都挡住 | 两邻帧均可见 |
|---|---:|---:|---:|---:|
| 0% | 0 | 0 | 0 | 14,400 |
| 10% | 1,440 | 1,140 | 300 | 12,960 |
| 25% | 3,600 | 2,880 | 720 | 10,800 |

`displacement_lr` 用低清像素。`center_to_neighbors_dxdy_lr` 给出从中心位置到各邻帧的采样偏移，顺序为前、后以及 `dx,dy`。`occlusion_level` 在受控集为数值 0、0.10、0.25；`occlusion_ratio / one_sided_ratio / both_ratio` 是有效区内实测比例。栏杆样例的 `occlusion_level` 是说明条件的文字标签，做定量分组时使用受控清单。

## 4. 文件字典

以下路径均相对于本目录。重复命名的 PNG 按规则列出；任取一张都能从文件名及对应清单查到它怎么来的。

| 文件 | 怎么得到的 | 用来做什么 |
|---|---|---|
| `README.md` | 根据这次实际生成的文件、样本口径和验收记录撰写 | 队友的复跑和接手说明。 |
| [prepare_data.py](prepare_data.py) | A 编写的解压、划分、降采样、样例生成及读取程序 | B、C 共用 `load_sample` 读取接口。 |
| [fetch_heldout.py](fetch_heldout.py) | A 编写的定量选帧下载程序，使用官方固定归档和 ZIP 校验值 | 补回受控测试使用的外加 46 张原帧，并写来源清单。 |
| [prepare_controlled.py](prepare_controlled.py) | A 编写的配对生成器，根据原图、位移和掩码绘制邻帧 | 生成 600 条受控记录、图像、真值掩码和总览。 |
| [verify_data.py](verify_data.py) · [verification.json](verification.json) | 前者独立读取产物做检查，后者是本机全量运行的结果 | 查真实划分与样例尺寸，逐条件核实中心、位移几何、掩码、面积和来源。 |
| [make_figure.py](make_figure.py) · [a_data_figure.png](a_data_figure.png) | 脚本读取实际样本拼出汇报图 | A 做幻灯片可直接使用；小组成员可对照图理解数据构造。 |
| [package_handoff.py](package_handoff.py) | A 编写的打包程序，按清单收集所需文件，生成后检查 ZIP 的 CRC | 在本目录运行 `python package_handoff.py`，正式包写入上一级的 `03_队友交接/`，样例小包写入其中的 `早期联调/`。用 `--out` 可将两个包输出到指定目录。 |
| `val_sharp.zip` | 作者发布的 REDS 清晰帧归档。小组工作区存放在 `../03_队友交接/`，B 收到后可放入解压目录的 `downloads/` | 提供训练、验证和自然视频测试所需的 3,000 张原帧。 |
| `REDS-NTIRE-2019.pdf` | 小组工作区在 `../01_项目资料/` 保存的 Nah 等人论文 | 报告中引用数据出处。题名为 *NTIRE 2019 Challenge on Video Deblurring and Super-Resolution: Dataset and Study*。[论文与引用](https://seungjunnah.github.io/Datasets/reds.html#reference) |
| `data/reds/val_sharp/<片段>/<8位帧号>.png` | 从上述官方 ZIP 解压，保留原图像素与文件名 | 自然视频三帧原料；只有选中的四个测试片段提供受控底图。 |
| `data/heldout/<片段>/00000050.png` | 从官方 `train_sharp.zip` 逐条提取，保留原始 PNG | 46 个额外测试底图；只进入受控集。 |
| [manifests/reds/splits.json](manifests/reds/splits.json) | 固定种子在片段层面划分后保存的编号表 | 检查数据隔离，所有方法共用。 |
| [manifests/reds/manifest.jsonl](manifests/reds/manifest.jsonl) | 在每段内部按帧序滑动三帧窗口写出 | B 的真实数据索引，每行给出三条原图路径、样本 ID 和划分。 |
| [manifests/heldout_sources.jsonl](manifests/heldout_sources.jsonl) | 下载 46 张原帧时保存的逐条凭据 | 查官方归档成员、固定版本、许可、字节数、CRC32、SHA-256。 |
| [controlled/sources.jsonl](controlled/sources.jsonl) | 生成受控集时汇总的 50 条底图记录 | 查底图、来源根目录、裁剪坐标、运动轴、种子和源文件哈希。 |
| [controlled/manifest.jsonl](controlled/manifest.jsonl) | 生成每一组条件时写出的 600 行索引 | C 按 `sample_id` 将模型预测与目标、两张掩码配对。 |
| `controlled/images/<来源>/hr_center.png、lr_center.png` | 从同一张原帧中心裁剪，再对高清图缩小 2 倍 | 每个来源的 12 组条件共用一张高清目标和一张低清中心输入。 |
| `controlled/images/<来源>/dDD_oOO_prev.png、dDD_oOO_next.png` | 移动裁剪窗、映射遮挡、双三次缩小生成 | 前后两帧。例：`d07_o25_prev.png` 为位移 7 个高清像素（3.5 个低清像素）、遮挡并集 25% 的前帧。 |
| `controlled/images/<来源>/oOO_mask_prev.png、oOO_mask_next.png` | 在高清中心坐标系绘制的黑白真值图，白色表示被对应邻帧遮挡 | 控制档位和分区评估。同一来源每档掩码供四个位移共用。 |
| [controlled/preview.png](controlled/preview.png) | 从编号 008 的全部 12 组真实产物拼图 | 行对应位移，列对应遮挡。每格依次展示前／中／后帧和掩码；橙为仅前帧遮挡，青为仅后帧遮挡，紫为两者都挡。 |
| [examples/manifest.jsonl](examples/manifest.jsonl) · [examples/preview.png](examples/preview.png) | 栏杆样例生成器写出两条索引，并将两组图并排展示 | 检查帧序、坐标和单侧遮挡。 |
| `examples/hr_center.png、lr_center.png、lr_next.png` | 程序绘制栏杆、平移裁剪并降采样 | 两条联调样例共用高清中心、低清中心和低清后帧。 |
| `examples/lr_prev_clear.png、lr_prev_blocked.png` | 同一前帧分别保留背景、加入矩形遮挡后降采样 | 两条联调样例之间唯一变化的输入帧。 |
| `examples/mask_zero.png、mask_prev.png` | 程序在高清中心坐标创建全黑掩码和前帧遮挡白块 | 验证无遮挡和只有前帧遮挡时的区域选取。 |

## 5. 从原帧重建，以及如何验收

小组工作区的原始 ZIP 集中在 `03_队友交接/`。如需从零还原，在 `02_A数据/` 中先运行下面的命令。收到交接包的队友可按第 1 节完成同一步骤。本地已有 3,000 张原帧时，直接从生成清单开始。

```bash
python prepare_data.py unpack-reds --archive "../03_队友交接/val_sharp.zip" --out data/reds/val_sharp
```

接下来在含本手册的目录运行以下命令。只有 `fetch_heldout.py` 需要联网，已有 46 张底图及对应来源清单时可跳过。

```bash
python prepare_data.py reds --root data/reds/val_sharp --out manifests/reds --seed 13
python prepare_data.py fixture --out examples
python fetch_heldout.py
python prepare_controlled.py --reds-root data/reds/val_sharp --splits manifests/reds/splits.json --extra-root data/heldout --extra-sources manifests/heldout_sources.jsonl --out controlled --seed 13
python verify_data.py --expect-sources 50 --report verification.json
python make_figure.py
```

预期全量结果为 `status: passed`，真实窗口 2,940 条、联调样例 2 条、受控样本 600 条，50 张底图均完成原文件哈希和中心裁剪核验。受控生成器再次写入相同目录时会比对输出；更改参数或图像库版本做对照时，请指定新的 `--out`。最终模型预测与指标由 B、C 在正式实验后补入其结果目录。

**来源署名。** 原片来自 Seungjun Nah 等人的 REDS 数据集，作者以 CC BY 4.0 发布。小组对选中的图像进行了裁剪、平移、合成遮挡与 2× 降采样；所有受控变换和合成样例由本包脚本生成。论文中的数据来源可引用 Nah et al., CVPR Workshops 2019。[作者主页](https://seungjunnah.github.io/Datasets/reds.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## 6. A 的录制讲稿（约 1 分钟）

> 我们研究的是，给模型前、中、后三张低清帧时，邻帧什么时候能帮它恢复中心帧里的细节。比如镜头移动时，同一把椅子的边缘在前后帧里会出现在不同位置；如果前帧里它又被挡住了，那一块就要看后帧还能提供多少信息。
>
> 我负责数据。训练用 REDS 的连续视频帧，自己缩小两倍，同时保留高清中心帧。我们按整段视频划分训练、验证和测试，避免同一段视频的相邻窗口跨组。我从 50 个留出片段各取一张底图，每张都做四档位移和三档遮挡，一共 600 组。看图的右边，上下两行的高清答案完全相同。再看左下角，橙色区域只在前帧被挡住，青色区域只在后帧被挡住。有了这两张掩码，我们就能单独测量模型在这些位置恢复得怎么样。下面由 B 介绍网络和对照组。
