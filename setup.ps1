# AgentVision setup script — Windows PowerShell
# Run: .\setup.ps1

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  AgentVision Setup" -ForegroundColor Cyan
Write-Host "  OpenCV + BLIP + MinerU Pipeline" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# 1. Python virtual environment
Write-Host "[1/3] Creating Python virtual environment..." -ForegroundColor Yellow
python -m venv venv
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Python not found. Install Python 3.10+ from https://www.python.org/downloads/" -ForegroundColor Red
    exit 1
}
Write-Host "  venv created." -ForegroundColor Green

# 2. Install packages (handle execution policy gracefully)
Write-Host "[2/3] Installing Python dependencies..." -ForegroundColor Yellow
$pipFailed = $false
try {
    & .\venv\Scripts\Activate.ps1 *>$null
    pip install -r requirements.txt -q
    if ($LASTEXITCODE -ne 0) { $pipFailed = $true }
} catch {
    # Execution policy blocked activation — install via venv python directly
    Write-Host "  (venv activation blocked by execution policy — using python -m pip)" -ForegroundColor DarkGray
    .\venv\Scripts\python.exe -m pip install -r requirements.txt -q
    if ($LASTEXITCODE -ne 0) { $pipFailed = $true }
}
if ($pipFailed) {
    Write-Host "ERROR: pip install failed. Try: Set-ExecutionPolicy RemoteSigned -Scope CurrentUser" -ForegroundColor Red
    exit 1
}
Write-Host "  Python packages installed." -ForegroundColor Green

# 3. MinerU CLI (standalone binary)
Write-Host "[3/3] Installing MinerU CLI (standalone binary)..." -ForegroundColor Yellow
try {
    irm https://cdn-mineru.openxlab.org.cn/open-api-cli/install.ps1 | iex
    Write-Host "  MinerU CLI installed." -ForegroundColor Green
} catch {
    Write-Host "  WARNING: MinerU CLI install failed (OCR won't be available)." -ForegroundColor Yellow
    Write-Host "  Install manually: irm https://cdn-mineru.openxlab.org.cn/open-api-cli/install.ps1 | iex" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Setup complete!" -ForegroundColor Green
Write-Host ""
Write-Host "  Activate environment:" -ForegroundColor White
Write-Host "    .\venv\Scripts\Activate.ps1" -ForegroundColor Gray
Write-Host ""
Write-Host "  Quick test:" -ForegroundColor White
Write-Host "    python vision.py --help" -ForegroundColor Gray
Write-Host "========================================" -ForegroundColor Cyan
