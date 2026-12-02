<#
  open_when_ready.ps1 - wait until the local server answers, then open the browser.

  Called (hidden) by start_webui.bat so the browser never lands on a
  "connection refused" page while the 2B model is still loading.
#>
param(
    [int]$Port = 7861,
    [int]$TimeoutSeconds = 180
)

$url = "http://127.0.0.1:$Port"
$deadline = (Get-Date).AddSeconds($TimeoutSeconds)

while ((Get-Date) -lt $deadline) {
    try {
        $r = Invoke-WebRequest -Uri "$url/api/health" -UseBasicParsing -TimeoutSec 2
        if ($r.StatusCode -eq 200) {
            Start-Process $url
            return
        }
    } catch {
        # not listening yet
    }
    Start-Sleep -Milliseconds 700
}

# Server never came up: still show the URL so the user sees something useful.
Start-Process $url
