# Lets the phone in, from the home network only. Must be there before she first listens: otherwise Windows asks in its own window and at once
# writes a block for her, and a block wins over any later allow. Prints "ok", "asked" (allowed now) or "no". -Look: only says, changes nothing.
param([switch]$Look)
if ($PSVersionTable.PSVersion.Major -eq 5) { $env:PSModulePath = "$([Environment]::GetFolderPath('MyDocuments'))\WindowsPowerShell\Modules;$env:ProgramFiles\WindowsPowerShell\Modules;$env:windir\System32\WindowsPowerShell\v1.0\Modules" }      # started from PowerShell 7 it would get the modules of that one, and they do not load here
$root = Split-Path $PSScriptRoot; Set-Location $root
$port = 47900; if (Test-Path data\setup.json) { $p = (Get-Content data\setup.json -Raw | ConvertFrom-Json).port; if ($p) { $port = $p } } elseif ($env:LIVING_AI_PORT) { $port = [int]$env:LIVING_AI_PORT }
# The firewall knows Python by where its file really is, not by the folder link that leads there
$at = ((Get-Content .venv\pyvenv.cfg | Where-Object { $_ -match '^home = ' }) -replace '^home = ', '').TrimEnd('\')
$to = (Get-Item -LiteralPath $at).Target | Select-Object -First 1
if ($to) { $at = if ([IO.Path]::IsPathRooted($to)) { $to } else { Join-Path (Split-Path $at) $to } }
$py = Join-Path $at 'python.exe'
$r = @(Get-NetFirewallApplicationFilter -Program $py -ErrorAction SilentlyContinue | Get-NetFirewallRule | Where-Object { "$($_.Enabled)" -eq 'True' -and "$($_.Direction)" -eq 'Inbound' -and "$($_.Profile)" -match 'Private|Any' })
if (($r | Where-Object { "$($_.Action)" -eq 'Allow' }) -and -not ($r | Where-Object { "$($_.Action)" -eq 'Block' })) { 'ok'; exit 0 }
if ($Look) { 'no'; exit 1 }
$name = "LivingAI-$port"
$do = @"
`$py = '$($py -replace "'", "''")'
Get-NetFirewallApplicationFilter -Program `$py -ErrorAction SilentlyContinue | Get-NetFirewallRule | Where-Object Action -eq Block | Remove-NetFirewallRule
Remove-NetFirewallRule -Name '$name*' -ErrorAction SilentlyContinue
`$c = @{ DisplayName = 'Living AI (home network only)'; Direction = 'Inbound'; Program = `$py }
New-NetFirewallRule @c -Name '$name-tcp' -Action Allow -Protocol TCP -LocalPort $port -RemoteAddress LocalSubnet -Profile Private
New-NetFirewallRule @c -Name '$name-udp' -Action Allow -Protocol UDP -RemoteAddress LocalSubnet -Profile Private
New-NetFirewallRule @c -Name '$name-away' -Action Block -Profile Public
"@
try {
    Start-Process powershell.exe -Verb RunAs -Wait -WindowStyle Hidden -ArgumentList '-NoProfile', '-EncodedCommand', ([Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($do)))
    'asked'
} catch { 'no'; exit 1 }
