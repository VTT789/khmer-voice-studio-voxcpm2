<#
  publish.ps1 - push the working folder to GitHub.

  Why a staging folder: Git for Windows cannot create .git inside this
  Japanese-named OneDrive path (fatal: could not open '...\.git' for writing),
  so the repository lives in an ASCII path and this script mirrors the working
  folder into it before committing.

  Usage:
      powershell -ExecutionPolicy Bypass -File .\publish.ps1
      powershell -ExecutionPolicy Bypass -File .\publish.ps1 -Message "Add X"
#>
param(
    [string]$Message = "",
    [string]$Staging = "C:\voxcpm2-khmer-repo",
    [string]$Remote  = "origin",
    [string]$Branch  = "main"
)

$ErrorActionPreference = "Stop"
$src = $PSScriptRoot

if (-not (Test-Path $Staging)) { throw "staging repo not found: $Staging (clone the repo there first)" }

$exclude = @(".git", ".tmp", "__pycache__", "models", "outputs", "refs", "voices", ".venv")
robocopy $src $Staging /MIR /XD @exclude /XF *.log *.pyc /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy failed with code $LASTEXITCODE" }

Set-Location $Staging
git add -A
$changes = git status --porcelain
if (-not $changes) { Write-Host "nothing to publish - already up to date"; return }

if (-not $Message) { $Message = "Update " + (Get-Date -Format "yyyy-MM-dd HH:mm") }
git commit -q -m $Message
git push $Remote $Branch
Write-Host ("published: " + (git log --oneline -1))
