# Starts Living AI on this PC (if it is not running) and opens the page with the pairing code.
if ($PSVersionTable.PSVersion.Major -eq 5) { $env:PSModulePath = "$([Environment]::GetFolderPath('MyDocuments'))\WindowsPowerShell\Modules;$env:ProgramFiles\WindowsPowerShell\Modules;$env:windir\System32\WindowsPowerShell\v1.0\Modules" }      # started from PowerShell 7 it would get the modules of that one, and they do not load here
$root = Split-Path $PSScriptRoot; Set-Location $root
$port = 47900; if (Test-Path data\setup.json) { $p = (Get-Content data\setup.json -Raw | ConvertFrom-Json).port; if ($p) { $port = $p } }
$page = "http://127.0.0.1:$($port + 1)/"
Add-Type -AssemblyName PresentationFramework
# Start Python by its real path: a firewall rule fits only the exact path, and the project's own python.exe goes through a link
$py = Join-Path ((Get-Content .venv\pyvenv.cfg | Where-Object { $_ -match '^home = ' }) -replace '^home = ', '') python.exe
function Up { try { (Invoke-WebRequest $page -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200 } catch { $false } }
# The phone must be allowed in once: home network only. Windows asks for approval. Quiet: nobody is there to approve; the next opening asks.
if ($args -notcontains '-quiet' -and (& "$PSScriptRoot\allow.ps1") -eq 'no') {
    [System.Windows.MessageBox]::Show("בלי האישור הזה הטלפון לא יוכל להתחבר. אפשר לאשר בהפעלה הבאה.", "Living AI") | Out-Null
}
if (-not (Up)) {
    $env:PYTHONPATH = "backend"; $env:LIVING_AI_WARM = "1"; $env:__PYVENV_LAUNCHER__ = "$root\.venv\Scripts\python.exe"; New-Item -ItemType Directory -Force logs | Out-Null
    $run = Start-Process $py -ArgumentList '-X', 'utf8', '-m', 'living_ai' -WindowStyle Hidden -PassThru -RedirectStandardOutput logs\run.txt -RedirectStandardError logs\err.txt
    for ($i = 0; $i -lt 150 -and -not (Up) -and -not $run.HasExited; $i++) { Start-Sleep 1 }      # one that fell at once is not waited for
}
if (Up) { if ($args -notcontains '-quiet') { Start-Process $page } }
elseif ($args -contains '-quiet') { Write-Host "Living AI did not start: logs\err.txt"; exit 1 }
else { [System.Windows.MessageBox]::Show("Living AI לא עלה. הפרטים בקובץ logs\err.txt", "Living AI") | Out-Null }
