---
name: pdf-converter
description: "PDF & image toolkit powered by MinerU + OpenCV + BLIP AI vision. Convert PDF to Word/Markdown/HTML/LaTeX, OCR images, describe image content visually, extract tables/formulas, deep character appearance analysis. Supports 80+ languages."
---

# AgentVision Skill

## How to Install This Skill

### One-Click Setup

```bash
git clone https://github.com/<your-org>/AgentVision.git
cd AgentVision
setup.ps1   # Windows PowerShell
# or: bash setup.sh   # macOS / Linux
```

Then copy the skill definition into place:

```bash
mkdir -p .agents/skills/pdf-converter
cp SKILL.md .agents/skills/pdf-converter/
```

### Manual Setup

1. Copy this `SKILL.md` into `.agents/skills/pdf-converter/`
2. Put `vision.py` and `requirements.txt` in your project root
3. Install:

```bash
python -m venv venv
source venv/Scripts/activate   # Windows
# source venv/bin/activate     # macOS/Linux
pip install -r requirements.txt

# Install MinerU CLI (standalone binary — NO Node.js required):
# Windows (PowerShell):
irm https://cdn-mineru.openxlab.org.cn/open-api-cli/install.ps1 | iex
# macOS / Linux:
# curl -fsSL https://cdn-mineru.openxlab.org.cn/open-api-cli/install.sh | sh
```

### Automatic Environment Handling

**CRITICAL — read this before running any vision.py command:**

When executing `python vision.py`, you MUST activate the virtual environment first. Always run:

```bash
cd <project-root>
source venv/Scripts/activate   # Windows
# source venv/bin/activate     # macOS/Linux
python vision.py <image> [options]
```

**Do NOT** run `python vision.py` without activating the venv — the required packages (opencv, torch, transformers) will not be found.

If `mineru-open-api` is not found as a command:
- It was installed as a standalone binary; try opening a new terminal
- Or reinstall: `irm https://cdn-mineru.openxlab.org.cn/open-api-cli/install.ps1 | iex` (Windows)
- Alternative: `npm i -g mineru-open-api` (requires Node.js 18+)

---

# Document to Markdown (MinerU Open API)

Convert PDF, images, Office docs, and more to clean Markdown using the MinerU Open API CLI.

## Quick Start (Token Free)

No API key required, works out of the box:

```bash
mineru-open-api flash-extract your-file.pdf
mineru-open-api flash-extract file.pdf -o ./output/
```

## Environment Setup

### Install MinerU CLI

**Recommended — standalone binary (NO Node.js required):**

```bash
# Windows (PowerShell):
irm https://cdn-mineru.openxlab.org.cn/open-api-cli/install.ps1 | iex

# macOS / Linux:
curl -fsSL https://cdn-mineru.openxlab.org.cn/open-api-cli/install.sh | sh
```

**Alternative methods:**
- npm (requires Node.js 18+): `npm i -g mineru-open-api`
- Python/uv: `uv tool install mineru-open-api`

> Verify: `mineru-open-api --help`

### Get Token (for high-precision extraction only)

1. Visit https://mineru.net/apiManage/token to get an API Token
2. Authenticate:

```bash
mineru-open-api auth
```

## Feature Overview

| Feature | Description |
|---|---|
| PDF / Scanned docs / Images | OCR recognition + layout analysis |
| Word / Excel / PPT | Document format conversion |
| Table recognition | Auto-detect and extract table structure |
| Formula recognition | LaTeX formula auto-recognition |
| Output formats | Markdown / HTML / LaTeX / DOCX / JSON |

## Core Workflow

Extraction is often just the first step. The typical flow is:

1. **Extract** — Use `mineru-open-api` to convert the document to Markdown
2. **Read & Process** — Help the user with what they actually need

MinerU outputs raw Markdown — it doesn't interpret or restructure. If the user asks to "extract tables", "summarize the paper", or "find key findings", read the output and do that work. MinerU handles OCR and layout; you handle understanding.

For example:
- "Convert this PDF to markdown" → use `-o` to save to file, done
- "Extract tables from this paper" → use `-o` to save, then read and pull out tables
- "What does this paper say?" → stdout is fine, read directly and summarize

### Page Range Extraction Rule

When `--pages` is used with `-o` pointing to a **directory**, the CLI derives the output filename from the input file only. Multiple page-range extracts of the same file will overwrite each other.

**CRITICAL**: Always convert the output path to an **explicit file path** that includes the page range.

```bash
# WRONG — same file overwrites itself
mineru-open-api flash-extract report.pdf --pages 1-20  -o ./out/
mineru-open-api flash-extract report.pdf --pages 21-40 -o ./out/

# CORRECT — unique filenames per chunk
mineru-open-api flash-extract report.pdf --pages 1-20  -o ./out/report_p1-20.md
mineru-open-api flash-extract report.pdf --pages 21-40 -o ./out/report_p21-40.md
```

| User says | You generate |
|---|---|
| "Split report.pdf every 20 pages" | `-o ./out/report_p1-20.md`, `-o ./out/report_p21-40.md`... |
| "Extract pages 1-10 and 11-20" | `-o ./out/report_p1-10.md`, `-o ./out/report_p11-20.md` |

## Three Extraction Modes

### flash-extract — Fast, no auth

Best for quick reads. No API key, no setup.

```bash
mineru-open-api flash-extract report.pdf                               # to stdout
mineru-open-api flash-extract report.pdf -o ./output/                  # save to file
mineru-open-api flash-extract report.pdf -o ./output/report_p1-10.md   # page range
mineru-open-api flash-extract report.pdf -o ./output/ --language en    # language hint
mineru-open-api flash-extract https://example.com/paper.pdf            # URL input
```

**Supports:** PDF, images (PNG, JPG, WebP...), DOCX, PPTX, Excel (XLS, XLSX)
**Limits:** 10 MB / 20 pages per document
**Output:** Markdown only

### vision — Image Recognition Pipeline (OpenCV + BLIP + MinerU)

Three-stage local pipeline that bypasses Read tool and model vision limitations:
- **OpenCV** — Image loading, quality analysis (blur/brightness/contrast), CLAHE enhancement, denoising, sharpening, adaptive binarization
- **BLIP** — Local AI visual captioning using Salesforce/blip-image-captioning-base
- **MinerU** — OCR text/table/formula extraction from enhanced images

**Run environment:** All vision.py commands require the Python virtual environment to be activated first:

```bash
cd /path/to/AgentVision
source venv/Scripts/activate  # Windows
# source venv/bin/activate    # macOS/Linux
```

```bash
# Basic: enhance -> visual description
python vision.py image.png

# Deep character appearance analysis
python vision.py image.png --character

# OCR text extraction only
python vision.py image.png --ocr

# Full pipeline: description + OCR
python vision.py image.png --full

# More detailed AI description
python vision.py image.png --detail

# Heavy enhancement (blurry/low-quality images)
python vision.py image.png --enhance

# Quality analysis only (no model loading)
python vision.py image.png --info

# Batch processing
python vision.py img1.png img2.jpg img3.png

# Save enhanced image
python vision.py image.png -o ./enhanced/
```

**Dependencies:** `pip install -r requirements.txt`
**Model:** Salesforce/blip-image-captioning-base (~1GB, auto-download on first run, local, no network needed after download)
**Formats:** PNG, JPG, WebP, BMP (OpenCV supports more formats)

**OpenCV Preprocessing Modes:**

| Mode | Trigger | Operations |
|---|---|---|
| `vision` | Default / `--full` | CLAHE contrast + bilateral filter denoise + light sharpen |
| `ocr` | `--ocr` | CLAHE + heavy denoise + adaptive binarization |
| `heavy` | `--enhance` | CLAHE 3.0 + NlMeans denoise + strong sharpen |
| `none` | `--raw` | No preprocessing, original image |

**Use Cases:**
- "What's in this image?" / "Describe this" → `python vision.py image.png`
- "Extract text from this image" → `python vision.py image.png --ocr`
- Both → `python vision.py image.png --full`
- "Describe this character's appearance" → `python vision.py image.png --character`
- Blurry / low-light images → add `--enhance`
- Quick quality check → `python vision.py image.png --info`

**Character Analysis (`--character`) Output Dimensions:**

| Dimension | Method | Output |
|---|---|---|
| Color palette | K-means clustering (k=6) + HSV naming | Dominant colors, percentages |
| Head shape | Background separation → contours → circularity/solidity | Round / oval / angular / mecha |
| Eye detection | Brightness threshold → connected components → symmetry pairing | Eye count, spacing, color, position |
| Face orientation | Horizontal flip MSE | Front-facing / profile / angled |
| Texture | Local standard deviation | Smooth armor / detailed / complex |

**Three-Component Division:**

| | OpenCV | BLIP | MinerU |
|---|---|---|---|
| Enhancement/denoising | Yes | No | No |
| Quality analysis | Yes | No | No |
| Visual description (scene/character) | No | Yes | No |
| Text extraction | No | No | Yes |
| Table/formula recognition | No | No | Yes |
| Output format | Quality report | English caption | Markdown text |

If the user wants both visual description and text extraction, use `--full`.

### extract — High Resolution (Auth Required)

Use when the user needs full-fidelity output: preserved images, accurate tables, LaTeX formulas, or non-Markdown formats.

```bash
# High precision extraction
mineru-open-api extract file.pdf -o ./out/ -f md        # Markdown
mineru-open-api extract file.pdf -o ./out/ -f md,docx   # MD + Word
mineru-open-api extract file.pdf -o ./out/ -f latex     # LaTeX

# Other usage
mineru-open-api extract report.pdf                              # to stdout
mineru-open-api extract report.pdf -o ./out/                    # save with assets
mineru-open-api extract report.pdf -o ./out/report_p1-20.md --pages 1-20  # page range
mineru-open-api extract report.pdf -o ./out/ --ocr              # force OCR for scans
mineru-open-api extract *.pdf -o ./results/                     # batch
mineru-open-api extract --list files.txt -o ./results/          # from file list
```

**Supports:** PDF, images, DOC, DOCX, PPT, PPTX, HTML
**Limits:** 200 MB / 600 pages
**Output formats:** `md`, `json`, `html`, `latex`, `docx` (comma-separated with `-f`)

If not authenticated yet, guide the user to run `mineru-open-api auth` first.

## When to Use Which

| Situation | Tool |
|---|---|
| "What does this PDF say?" | flash-extract |
| Quick summary or browsing | flash-extract |
| "What's in this image?" / Describe visual content | vision.py (default) |
| "Describe this character's appearance" | vision.py --character |
| "Extract text from image" / OCR | vision.py --ocr |
| "Both description and text extraction" | vision.py --full |
| Blurry / low-light image | vision.py --enhance |
| Quick quality check (blur/brightness) | vision.py --info |
| Need preserved images/tables/formulas | extract |
| Document > 10 MB or > 20 pages | extract |
| Batch conversion | extract |
| Need DOCX/LaTeX/HTML output | extract |
| Scanned docs OCR | extract with `--ocr` |
| High precision / formal delivery | extract |

> **Rule of thumb:** Daily document conversion → `flash-extract`. Image recognition → `vision.py` (OpenCV + BLIP + MinerU). Full fidelity output → `extract`.

## Language Support

Default is `ch` (Chinese + English). Use `--language` for others:

| Language | Code | Language | Code |
|---|---|---|---|
| Chinese + English | `ch` | Japanese | `japan` |
| English | `en` | Korean | `korean` |
| French | `fr` | Chinese Traditional | `chinese_cht` |
| German | `de` | Spanish | `es` |
| Russian | `ru` | Arabic | `ar` |
| Portuguese | `pt` | Hindi | `hi` |
| Italian | `it` | Vietnamese | `vi` |

80+ languages supported. Use the PaddleOCR language code for any language not listed.

## Pre-execution Checklist

Before each MinerU command, verify:

1. **CLI installed:** Run `mineru-open-api --help` to confirm
2. **For high precision:** Run `mineru-open-api auth` to authenticate
3. **Token source:** https://mineru.net/apiManage/token

If the command is not found:
- It was installed as a standalone binary; try opening a new terminal
- Reinstall: `irm https://cdn-mineru.openxlab.org.cn/open-api-cli/install.ps1 | iex` (Windows) or `curl -fsSL https://cdn-mineru.openxlab.org.cn/open-api-cli/install.sh | sh` (macOS/Linux)
- Alternative: `npm i -g mineru-open-api` (requires Node.js 18+)

## Troubleshooting

- **Debug API requests:** Add `-v` flag (`mineru-open-api flash-extract report.pdf -v`)
- **CLI not found:** Reinstall the standalone binary:
  - Windows: `irm https://cdn-mineru.openxlab.org.cn/open-api-cli/install.ps1 | iex`
  - macOS/Linux: `curl -fsSL https://cdn-mineru.openxlab.org.cn/open-api-cli/install.sh | sh`
  - Alternative: `npm i -g mineru-open-api` (requires Node.js 18+)
- **vision.py "No module named cv2/torch/transformers":** The venv is not activated.
  Run `source venv/Scripts/activate` (Windows) or `source venv/bin/activate` (macOS/Linux) first.
- **Auth error on extract:** Run `mineru-open-api auth` (get token at https://mineru.net/apiManage/token)
- **Timeout on large files:** Increase with `--timeout 600`
- **Wrong language output:** Set `--language` explicitly

## Data Privacy

Both commands send documents to MinerU's API (mineru.net) for processing. This is a stateless API call with no persistent storage. MinerU is open-source by OpenDataLab (Shanghai AI Lab): https://github.com/opendatalab/MinerU

The vision.py pipeline (OpenCV + BLIP) runs locally — no data leaves your machine for visual description and character analysis.
