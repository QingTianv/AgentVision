#!/usr/bin/env bash
# AgentVision setup script — macOS / Linux
# Run: bash setup.sh

set -e

echo "========================================"
echo "  AgentVision Setup"
echo "  OpenCV + BLIP + MinerU Pipeline"
echo "========================================"
echo ""

# 1. Python virtual environment
echo "[1/3] Creating Python virtual environment..."
PYTHON=$(command -v python3 || command -v python)
if [ -z "$PYTHON" ]; then
    echo "ERROR: Python not found. Install Python 3.10+ from https://www.python.org/downloads/"
    exit 1
fi
$PYTHON -m venv venv
echo "  venv created."

# 2. Activate and install packages
echo "[2/3] Installing Python dependencies..."
source venv/bin/activate
pip install -r requirements.txt -q
echo "  Python packages installed."

# 3. MinerU CLI (standalone binary)
echo "[3/3] Installing MinerU CLI (standalone binary)..."
if curl -fsSL https://cdn-mineru.openxlab.org.cn/open-api-cli/install.sh | sh; then
    echo "  MinerU CLI installed."
else
    echo "  WARNING: MinerU CLI install failed (OCR won't be available)."
    echo "  Install manually: curl -fsSL https://cdn-mineru.openxlab.org.cn/open-api-cli/install.sh | sh"
fi

echo ""
echo "========================================"
echo "  Setup complete!"
echo ""
echo "  Activate environment:"
echo "    source venv/bin/activate"
echo ""
echo "  Quick test:"
echo "    python vision.py --help"
echo "========================================"
