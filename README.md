# AgentVision

> **Help text-only AI models (DeepSeek, etc.) work with images.**  
> A local preprocessing pipeline that converts images into structured text descriptions — OpenCV analysis + BLIP visual captioning + optional MinerU OCR. So non-vision models can *reason about* visual content without ever "seeing" it.

[English](#english) | [中文](#chinese)

### 🟢 Verified Working On

| Environment | Model | Status |
|---|---|---|
| **VSCode Claude Code Extension** | DeepSeek-v4-pro | ✅ Tested — character analysis, OCR, visual description |
| **Claude Code Terminal (CLI)** | DeepSeek / any text model | ✅ Compatible — same text pipeline |
| **Claude Code Desktop** | DeepSeek / any text model | ✅ Compatible — same text pipeline |

> AgentVision outputs **plain text**. Any AI model that reads text can consume it. The model itself doesn't need vision — that's the whole point.

---

<h2 id="english">English</h2>

## The Problem

When using **Claude Code in VSCode** with a **text-only model** (DeepSeek, etc.), images are inaccessible:

| Layer | Issue |
|---|---|
| **Read tool** | Returns `[Unsupported Image]` on PNG/JPG — VSCode extension doesn't render images |
| **Model** | No multimodal capability — models like DeepSeek only understand text |

This means you can't:
- Describe a character's appearance from a screenshot
- Extract text from an image (OCR)
- Analyze visual content in any form

## The Solution

We **can't make the model see** — DeepSeek won't magically become multimodal. But we can **convert images into structured text** before they reach the model:

A **three-stage preprocessing pipeline** that reads images locally, produces text, and hands it off to the model:

```
┌──────────────┐      ┌──────────────────┐      ┌──────────────────┐
│    Image     │ ──▶  │  1. OpenCV       │ ──▶  │  Quality Report  │
│  (any format)│      │  Preprocessing   │      │  Enhanced Image  │
└──────────────┘      └──────────────────┘      └──────────────────┘
                                                         │
                                    ┌────────────────────┴────────────────────┐
                                    ▼                                         ▼
                           ┌──────────────────┐                      ┌──────────────────┐
                           │  2. BLIP Model   │                      │  3. MinerU API   │
                           │  Visual Desc.    │                      │  OCR Extraction  │
                           └──────────────────┘                      └──────────────────┘
                                    │                                         │
                                    ▼                                         ▼
                           "a robot with           "Hello World\n
                            green eyes"             表格数据..."
```

| Stage | Tool | What It Does | Runs |
|---|---|---|---|
| 1 | **OpenCV** | Quality analysis (blur/brightness/contrast), CLAHE enhancement, denoising, sharpening, adaptive binarization | Local |
| 2 | **BLIP** | AI visual captioning — Salesforce/blip-image-captioning-base | Local (~1GB model) |
| 3 | **MinerU** | OCR text/table/formula extraction | Cloud API (free tier) |

Additionally, for **character appearance analysis**, we built a deep OpenCV-based analyzer that extracts structured descriptions without any AI model:

| Dimension | Method | Output |
|---|---|---|
| Color palette | K-means clustering + HSV naming | Dominant colors with percentages |
| Head shape | Background separation → contours → circularity/solidity | Round / oval / angular / mecha |
| Eye detection | Brightness threshold → connected components → symmetry pairing | Eye count, spacing, color, position |
| Face orientation | Horizontal flip MSE symmetry | Front-facing / profile / angled |
| Texture | Local standard deviation | Smooth / detailed / complex armor |

### Real-World Example

Here's AgentVision analyzing a game character screenshot in VSCode with DeepSeek — the model can't see the image, but it reads the AgentVision output and reasons about the character:

**Input:** A 188×190 game screenshot  
**Command:** `python vision.py screenshot.png --character`

```
--- screenshot.png (188x190) ---
  Blur: sharp (1495.5)   Brightness: normal (75.4)   Contrast: normal (59.3)

  ============  Character Appearance Deep Analysis  ============

  -- Color Palette --
  Dominant: pure black (35%)
  Full palette:
    ########## pure black (34.9%)
    ####### dark blue (23.4%)
    #### blue (16.3%)
    #### light gray (13.8%)
    # white/bright-white (6.3%)

  -- Silhouette --
  Complex polygon — mecha/alien silhouette, angular
  Concavities/protrusions (possible armor plating)

  -- Eyes / Highlights --
  Detected white/silver bright spots (distance 83px) at 20% from top — likely eyes

  -- Face Orientation --
  Asymmetric — likely profile / 30-degree angle

  -- Texture --
  Rich texture — dense details (complex mechanical/armor)

  -- Trait Tags --
  pure black, dark blue, blue, light gray, white/bright-white
```

**What the AI agent then understands:** "This is a dark blue-black mecha character with angular armor plating, white/silver eyes, viewed from a side angle. The surface is heavily detailed, suggesting complex mechanical design."

→ No cloud API. No vision model on the AI side. Just a structured text report that any text-only model can digest.

## Quick Start

### Prerequisites

| Dependency | Version | Install Link | Notes |
|---|---|---|---|
| Python | ≥ 3.10 | https://www.python.org/downloads/ | Required |
| Git (optional) | any | https://git-scm.com/ | For cloning |

> **MinerU OCR is installed via a standalone binary — no Node.js required.**

### One-Command Setup

```bash
# Clone and run setup
git clone https://github.com/<your-org>/AgentVision.git
cd AgentVision

# Windows (PowerShell):
.\setup.ps1

# macOS / Linux:
bash setup.sh
```

This installs Python dependencies, the MinerU CLI, and creates the virtual environment — all in one step.

### Manual Installation

```bash
# 1. Create virtual environment
python -m venv venv

# 2. Activate
# Windows:     source venv/Scripts/activate
# macOS/Linux: source venv/bin/activate

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Install MinerU CLI (standalone binary — no Node.js needed)
# Windows (PowerShell):
irm https://cdn-mineru.openxlab.org.cn/open-api-cli/install.ps1 | iex
# macOS / Linux:
# curl -fsSL https://cdn-mineru.openxlab.org.cn/open-api-cli/install.sh | sh
```

> **Note:** First run will automatically download the BLIP model (~1GB) from HuggingFace. A China mirror (hf-mirror.com) is configured by default.

### Usage

```bash
# Activate environment first
source venv/Scripts/activate

# Basic: enhance → visual description
python vision.py photo.jpg

# Character appearance deep analysis
python vision.py photo.jpg --character

# OCR text extraction only
python vision.py photo.jpg --ocr

# Full pipeline: description + OCR
python vision.py photo.jpg --full

# Heavy enhancement for low-quality images
python vision.py photo.jpg --enhance

# More detailed AI description
python vision.py photo.jpg --detail

# Quality analysis only (no model)
python vision.py photo.jpg --info

# Save enhanced image
python vision.py photo.jpg -o ./output/

# Batch processing
python vision.py img1.png img2.jpg img3.png
```

### All CLI Flags

| Flag | Description |
|---|---|
| `--character` | Deep character appearance analysis (OpenCV structured) |
| `--ocr` | OCR text extraction via MinerU |
| `--full` | Full pipeline: visual description + OCR |
| `--enhance` | Heavy enhancement for blurry/low-quality images |
| `--detail` | More detailed BLIP description |
| `--info` | Image quality analysis only |
| `--raw` | Skip preprocessing, describe original image |
| `-o DIR` | Save enhanced image to directory |

### Claude Code Skill Integration

Copy `SKILL.md` to your project's `.agents/skills/` directory to enable the `/pdf-converter` skill. Once installed, Claude Code will automatically use `vision.py` for image recognition tasks without manual command entry.

See [SKILL.md](SKILL.md) for the full skill definition.

## Architecture

```
vision.py
│
├── opencv (cv2)
│   ├── analyze_quality()      Image quality assessment
│   ├── enhance()              CLAHE + denoise + sharpen
│   ├── ocr_prep()             Adaptive threshold binarization
│   ├── load_and_preprocess()  Unified preprocessing pipeline
│   └── analyze_character()    Deep character appearance analysis
│       ├── K-means color clustering
│       ├── Background separation + contour analysis
│       ├── Eye/highlight detection + symmetry pairing
│       ├── Face orientation (flip MSE)
│       └── Texture complexity
│
├── transformers (BLIP)
│   └── describe()             Salesforce/blip-image-captioning-base
│
└── subprocess (MinerU)
    └── ocr_extract()          mineru-open-api flash-extract
```

## Dependencies

| Package | Version Tested | Purpose | Source |
|---|---|---|---|
| opencv-python | 4.13 | Image preprocessing & analysis | https://pypi.org/project/opencv-python/ |
| torch | 2.x | BLIP model runtime | https://pytorch.org/ |
| transformers | 4.x | BLIP model loading | https://huggingface.co/docs/transformers |
| pillow | latest | PIL Image conversion | https://pypi.org/project/Pillow/ |
| mineru-open-api | latest | OCR extraction (optional) | Standalone binary — see install section |

### BLIP Model

- **Model:** `Salesforce/blip-image-captioning-base`
- **Size:** ~1GB (auto-download on first run)
- **Source:** https://huggingface.co/Salesforce/blip-image-captioning-base
- **Mirror:** https://hf-mirror.com (used by default; set `HF_ENDPOINT` to override)

## File Structure

```
AgentVision/
├── README.md          # This file
├── vision.py          # Main pipeline script
├── SKILL.md           # Claude Code skill definition
├── requirements.txt   # Python dependencies
├── setup.ps1          # Windows one-click setup
├── setup.sh           # macOS/Linux one-click setup
└── .gitignore         # Git ignore rules
```

## License

MIT

---

<h2 id="chinese">中文</h2>

> ⚠️ **免责声明：** 本项目为独立开源项目，与 OpenDataLab、上海人工智能实验室及 MinerU 项目**无任何关联、背书或赞助关系**。"MinerU" 为其权利所有人的商标。本项目仅使用 MinerU 的公开 CLI 作为可选的 OCR 后端。

### 🟢 已验证可用环境

| 环境 | 模型 | 状态 |
|---|---|---|
| **VSCode Claude Code 扩展** | DeepSeek-v4-pro | ✅ 已实测 — 角色分析、OCR、视觉描述 |
| **Claude Code 终端 (CLI)** | DeepSeek / 任意文本模型 | ✅ 兼容 — 同一套文本管线 |
| **Claude Code 桌面版** | DeepSeek / 任意文本模型 | ✅ 兼容 — 同一套文本管线 |

> AgentVision 输出的是**纯文本**。任何能读文字的 AI 模型都能消费它。模型本身不需要视觉能力——这正是本项目的意义。

## 解决的问题

**VSCode Claude Code 扩展 + 纯文本模型（如 DeepSeek）** 的组合无法处理图片：

| 层面 | 问题 |
|---|---|
| **Read 工具** | VSCode 扩展不支持图片渲染，PNG/JPG 返回 `[Unsupported Image]` |
| **模型本身** | 非多模态模型只能理解文字，无法直接"看到"图片内容 |

典型困境：
- 用户分享截图/角色图片 → 无法描述内容
- 需要从图片中提取文字 → 无法 OCR
- 需要分析角色外貌特征 → 完全不可行

## 解决思路

我们**不能改变模型**——DeepSeek 不会因此变成多模态。但我们可以在图片被喂给模型之前，先将其**转换为结构化的文字描述**：

**三阶段预处理管线**，在本地读取图片文件，产出文本，再交给模型理解：

```
图片 ──▶ OpenCV 预处理 ──▶ 质量报告 + 增强图片
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
        BLIP 视觉描述                    MinerU OCR 提取
        (本地 AI 模型)                   (云端 API)
              │                               │
              ▼                               ▼
        "绿色眼睛的机器人"              "Hello World\n表格数据..."
```

| 阶段 | 工具 | 功能 | 运行方式 |
|---|---|---|---|
| 1 | **OpenCV** | 质量分析（模糊度/亮度/对比度）、CLAHE 增强、去噪、锐化、自适应二值化 | 本地 |
| 2 | **BLIP** | AI 视觉描述 — Salesforce/blip-image-captioning-base | 本地（~1GB 模型） |
| 3 | **MinerU** | OCR 文字/表格/公式提取 | 云端 API（免费额度） |

此外，针对**角色容貌描述**，我们构建了基于 OpenCV 的深度结构化分析器，无需 AI 模型即可输出详尽的视觉特征报告：

| 维度 | 分析方法 | 输出内容 |
|---|---|---|
| 色彩 | K-means 聚类 + HSV 色彩命名 | 主色调及占比、完整色板 |
| 轮廓形状 | 背景分离 → 轮廓检测 → 圆形度/凸包固实度 | 头型（圆/椭圆/角形/机甲）、轮廓平滑度、宽高比 |
| 眼睛/高亮 | 亮度阈值 → 连通域 → 对称配对 | 眼睛数量、间距、颜色、位置 |
| 面部朝向 | 水平翻转 MSE 对称性 | 正面/侧面/斜角 |
| 材质纹理 | 局部标准差 | 光滑装甲 / 细节密集 / 适中 |

### 真实落地案例

下面是 AgentVision 在 VSCode + DeepSeek 环境中分析一张游戏角色截图的完整过程——模型无法"看到"图片，但通过 AgentVision 的输出文字，可以准确理解角色外貌：

**输入：** 一张 188×190 的游戏角色截图  
**命令：** `python vision.py screenshot.png --character`

![游戏角色截图](Screenshot%202026-06-24%20010346.png)


```
--- screenshot.png (188x190) ---
  模糊度: 锐利 (1495.5)   亮度: 正常 (75.4)   对比度: 正常 (59.3)

  ============  角色容貌深度分析  ============

  -- 色彩 --
  主色调: 纯黑为主 (35%)
  完整色板:
    ########## 纯黑 (34.9%)
    ####### 暗蓝色 (23.4%)
    #### 蓝色 (16.3%)
    #### 浅灰 (13.8%)
    # 白色/亮白 (6.3%)

  -- 轮廓 --
  复杂多边形 — 机甲/异形轮廓，棱角分明
  轮廓有凹陷/凸起（可能有装甲结构）
  比例匀称

  -- 眼睛/高亮 --
  检测到一对白色/银白亮点（间距 83px），位于图片上方 20% — 很可能是双眼

  -- 面部朝向 --
  强烈不对称 — 侧面/斜角拍摄

  -- 材质 --
  纹理丰富 — 细节密集（复杂机械/装甲）

  -- 特征标签 --
  纯黑, 暗蓝色, 蓝色, 浅灰, 白色/亮白
```

**AI Agent 理解到的内容：** "这是一个暗蓝黑色调的机甲角色，棱角分明的装甲轮廓，银白色双眼，侧脸朝向。表面细节丰富，是复杂的机械设计风格。"

→ 没有云端视觉 API。模型端没有任何视觉能力。只是一份结构化文字报告，任何纯文本模型都能消化。

## 快速开始

### 环境要求

| 依赖 | 版本 | 下载链接 | 说明 |
|---|---|---|---|
| Python | ≥ 3.10 | https://www.python.org/downloads/ | 必须安装 |
| Git（可选） | 任意版本 | https://git-scm.com/ | 用于克隆项目 |

> **MinerU OCR 使用独立二进制安装，无需 Node.js。**

### 一键安装

```bash
# 克隆后运行安装脚本
git clone https://github.com/<your-org>/AgentVision.git
cd AgentVision

# Windows (PowerShell):
.\setup.ps1

# macOS / Linux:
bash setup.sh
```

Python 依赖、MinerU CLI、虚拟环境，一步完成。

### 手动安装

```bash
# 1. 创建虚拟环境
python -m venv venv

# 2. 激活
# Windows:     source venv/Scripts/activate
# macOS/Linux: source venv/bin/activate

# 3. 安装 Python 依赖
pip install -r requirements.txt

# 4. 安装 MinerU CLI（独立二进制，无需 Node.js）
# Windows (PowerShell):
irm https://cdn-mineru.openxlab.org.cn/open-api-cli/install.ps1 | iex
# macOS / Linux:
# curl -fsSL https://cdn-mineru.openxlab.org.cn/open-api-cli/install.sh | sh
```

> **注意：** 首次运行会自动从 HuggingFace 下载 BLIP 模型（约 1GB）。国内用户默认使用 hf-mirror.com 镜像加速。

### 使用方法

```bash
# 先激活环境
source venv/Scripts/activate

# 基础用法：增强 → AI 视觉描述
python vision.py 图片.jpg

# 角色容貌深度分析
python vision.py 图片.jpg --character

# 仅 OCR 文字提取
python vision.py 图片.jpg --ocr

# 全管道：描述 + OCR
python vision.py 图片.jpg --full

# 重度增强（模糊/低质量图片）
python vision.py 图片.jpg --enhance

# 更详细的 AI 描述
python vision.py 图片.jpg --detail

# 仅质量分析（不加载模型）
python vision.py 图片.jpg --info

# 保存增强后的图片
python vision.py 图片.jpg -o ./output/

# 批量处理
python vision.py img1.png img2.jpg img3.png
```

### 全部 CLI 参数

| 参数 | 说明 |
|---|---|
| `--character` | 角色容貌深度分析（OpenCV 结构化描述） |
| `--ocr` | MinerU OCR 文字提取 |
| `--full` | 全管道：视觉描述 + OCR |
| `--enhance` | 重度增强（适合模糊/低质量图片） |
| `--detail` | 更详细的 BLIP 视觉描述 |
| `--info` | 仅图像质量分析（不加载模型） |
| `--raw` | 不做预处理，直接描述原图 |
| `-o DIR` | 保存增强后的图片到指定目录 |

### Claude Code Skill 集成

将 `SKILL.md` 复制到项目的 `.agents/skills/` 目录即可启用 `/pdf-converter` 技能。安装后，Claude Code 会自动调用 `vision.py` 处理图像识别任务，无需手动输入命令。

详见 [SKILL.md](SKILL.md)。

## 技术架构

```
vision.py
│
├── opencv (cv2)
│   ├── analyze_quality()      图像质量评估
│   ├── enhance()              CLAHE 对比度增强 + 去噪 + 锐化
│   ├── ocr_prep()             自适应阈值二值化
│   ├── load_and_preprocess()  统一预处理管线
│   └── analyze_character()    角色容貌深度分析
│       ├── K-means 颜色聚类
│       ├── 背景分离 + 轮廓分析
│       ├── 眼部/高亮检测 + 对称配对
│       ├── 面部朝向（翻转 MSE）
│       └── 纹理复杂度
│
├── transformers (BLIP)
│   └── describe()             Salesforce/blip-image-captioning-base
│
└── subprocess (MinerU)
    └── ocr_extract()          mineru-open-api flash-extract
```

## 模型与依赖详情

### Python 包

| 包名 | 测试版本 | 用途 | 来源 |
|---|---|---|---|
| opencv-python | 4.13 | 图像预处理 & 分析 | https://pypi.org/project/opencv-python/ |
| torch | 2.x | BLIP 模型运行时 | https://pytorch.org/ |
| transformers | 4.x | BLIP 模型加载 | https://huggingface.co/docs/transformers |
| pillow | latest | PIL 图像转换 | https://pypi.org/project/Pillow/ |

### BLIP 视觉模型

- **模型名称：** `Salesforce/blip-image-captioning-base`
- **大小：** ~1GB（首次运行自动下载）
- **来源：** https://huggingface.co/Salesforce/blip-image-captioning-base
- **国内镜像：** https://hf-mirror.com（默认启用，可通过 `HF_ENDPOINT` 环境变量覆盖）

### MinerU OCR CLI（可选）

**推荐：独立二进制安装（无需 Node.js）：**

```bash
# Windows (PowerShell):
irm https://cdn-mineru.openxlab.org.cn/open-api-cli/install.ps1 | iex

# macOS / Linux:
curl -fsSL https://cdn-mineru.openxlab.org.cn/open-api-cli/install.sh | sh
```

**备选安装方式：**
- npm（需 Node.js 18+）: `npm i -g mineru-open-api`
- Python/uv: `uv tool install mineru-open-api`

- **无需 Token：** `flash-extract` 命令免费使用（10MB / 20 页限制）
- **需要 Token（高精度）：** 访问 https://mineru.net/apiManage/token 获取免费 Token，然后运行 `mineru-open-api auth` 认证
- **更多信息：** https://github.com/opendatalab/MinerU

## 文件结构

```
AgentVision/
├── README.md          # 项目文档（本文件）
├── vision.py          # 主程序
├── SKILL.md           # Claude Code skill 定义
├── requirements.txt   # Python 依赖清单
├── setup.ps1          # Windows 一键安装脚本
├── setup.sh           # macOS/Linux 一键安装脚本
└── .gitignore         # Git 忽略规则
```

## 常见问题

### Q: 为什么不直接用 Claude 的 Read 工具看图？

A: VSCode Claude Code 扩展的 Read 工具不支持图片渲染（返回 `[Unsupported Image]`），且 DeepSeek 等非 Claude 模型本身不具备多模态视觉能力。本项目通过本地管线彻底绕开这两个限制。

### Q: BLIP 模型描述准确吗？

A: BLIP-image-captioning-base 是一个基础级模型，能识别明显的物体、颜色、场景，但对复杂细节（如角色的具体造型、品牌标志）能力有限。`--character` 模式通过 OpenCV 像素分析弥补了这一不足，两者互补。

### Q: MinerU OCR 需要联网吗？免费吗？

A: `flash-extract` 需要联网调用 MinerU API，但**完全免费**，无需注册或 Token。高精度 `extract` 模式需要免费 Token。

### Q: 能在没有 GPU 的机器上跑吗？

A: 可以。BLIP-base 模型（~1GB）在 CPU 上运行，推理时间约 3-10 秒。OpenCV 分析更是秒级完成。

## 开源协议

MIT
