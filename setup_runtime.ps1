<#
  setup_runtime.ps1  -  one-time installer for the VoxCPM2 Khmer voice runtime.

  Installs into C:\voxcpm2-khmer-runtime by default (override with -RuntimeDir):
    venv\        Python 3.12 venv with CUDA PyTorch + voxcpm
    models\      VoxCPM2 weights (~4.5 GB)
    cache\       HuggingFace cache
    refs\        reference voice recordings used for cloning
    outputs\     generated audio

  Run it from a normal PowerShell window (no admin needed):
      powershell -ExecutionPolicy Bypass -File .\setup_runtime.ps1
#>
[CmdletBinding()]
param(
    [string]$RuntimeDir = 'C:\voxcpm2-khmer-runtime',
    [string]$TorchIndex = 'https://download.pytorch.org/whl/cu126'
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

function Log($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $msg
    Write-Host $line
    Add-Content -Path (Join-Path $RuntimeDir 'setup.log') -Value $line
}

$BundledPython = 'C:\Users\cheav\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe'
$VenvPython = Join-Path $RuntimeDir 'venv\Scripts\python.exe'

New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
foreach ($d in 'models', 'cache', 'refs', 'outputs', 'downloads') {
    New-Item -ItemType Directory -Force -Path (Join-Path $RuntimeDir $d) | Out-Null
}

$env:HF_HOME = Join-Path $RuntimeDir 'cache'
$env:PIP_CACHE_DIR = Join-Path $RuntimeDir 'downloads\pip'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:HF_HUB_ENABLE_HF_TRANSFER = '0'

# ---------------------------------------------------------------- 1. venv
if (-not (Test-Path $VenvPython)) {
    $host_py = if (Test-Path $BundledPython) { $BundledPython } else { 'python' }
    Log "Creating venv with $host_py"
    & $host_py -m venv (Join-Path $RuntimeDir 'venv')
    if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }
}
Log ("Python: " + (& $VenvPython --version))

& $VenvPython -m pip install --upgrade pip setuptools wheel 2>&1 | Out-Null
Log "pip upgraded to $(& $VenvPython -m pip --version)"

# ---------------------------------------------------------------- 2. CUDA PyTorch
$torchOk = $false
try {
    $v = & $VenvPython -c "import torch;print(torch.__version__)" 2>$null
    if ($v -like '*+cu*') { $torchOk = $true; Log "PyTorch already present: $v" }
} catch { }

if (-not $torchOk) {
    Log "Installing CUDA PyTorch from $TorchIndex (this is the big download, ~2.5 GB)..."
    & $VenvPython -m pip install --no-cache-dir torch torchaudio --index-url $TorchIndex
    if ($LASTEXITCODE -ne 0) { throw "PyTorch install failed" }
}

Log "Checking CUDA..."
& $VenvPython -c @"
import torch
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print('gpu', p.name, round(p.total_memory/1024**3, 1), 'GB  sm', p.major, p.minor)
"@

# ---------------------------------------------------------------- 3. voxcpm
Log "Installing voxcpm..."
& $VenvPython -m pip install voxcpm 2>&1 | Tee-Object -FilePath (Join-Path $RuntimeDir 'setup.log') -Append | Out-Null
if ($LASTEXITCODE -ne 0) {
    Log "Full install failed; retrying without deps + minimal set"
    & $VenvPython -m pip install --no-deps voxcpm
    & $VenvPython -m pip install transformers einops soundfile librosa safetensors huggingface-hub `
        pydantic tqdm simplejson sortedcontainers addict inflect wetext numpy scipy
    if ($LASTEXITCODE -ne 0) { throw "voxcpm install failed" }
}

& $VenvPython -c "import voxcpm, soundfile, transformers; print('voxcpm', voxcpm.__version__ if hasattr(voxcpm,'__version__') else 'ok', '| transformers', transformers.__version__)"

# ---------------------------------------------------------------- 4. weights
$modelDir = Join-Path $RuntimeDir 'models\VoxCPM2'
Log "Downloading VoxCPM2 weights to $modelDir (~4.5 GB)..."
& $VenvPython -c @"
from huggingface_hub import snapshot_download
p = snapshot_download('openbmb/VoxCPM2', local_dir=r'$modelDir', max_workers=8)
print('downloaded to', p)
"@
if ($LASTEXITCODE -ne 0) { throw "model download failed" }

$sizeGb = [math]::Round(((Get-ChildItem $modelDir -Recurse -File | Measure-Object Length -Sum).Sum / 1GB), 2)
Log "Model size on disk: $sizeGb GB"
Log "DONE. Runtime ready at $RuntimeDir"
