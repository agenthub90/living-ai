# Stops this copy of the backend and the engines it started; touches nothing else.
if ($PSVersionTable.PSVersion.Major -eq 5) { $env:PSModulePath = "$([Environment]::GetFolderPath('MyDocuments'))\WindowsPowerShell\Modules;$env:ProgramFiles\WindowsPowerShell\Modules;$env:windir\System32\WindowsPowerShell\v1.0\Modules" }      # started from PowerShell 7 it would get the modules of that one, and they do not load here
$root = Split-Path $PSScriptRoot; $port = 47900
if (Test-Path "$root\data\setup.json") { $p = (Get-Content "$root\data\setup.json" -Raw | ConvertFrom-Json).port; if ($p) { $port = $p } }
$mine = @(Get-NetTCPConnection -State Listen -LocalPort $port, ($port + 1) -ErrorAction SilentlyContinue | ForEach-Object OwningProcess | Select-Object -Unique)
$all = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match '-m living_ai\s*$' })
# One that hangs before it listens belongs to nobody's port: it is ours when this is the only copy on the computer
$go = @($all | Where-Object { $mine -contains $_.ProcessId -or $mine -contains $_.ParentProcessId })
if (-not $go -and $port -eq 47900) { $go = $all | Where-Object { $id = $_.ProcessId; -not (Get-NetTCPConnection -State Listen -OwningProcess $id -ErrorAction SilentlyContinue) } }
$go | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false }
Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -like "$root\third_party\llama\*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false }
