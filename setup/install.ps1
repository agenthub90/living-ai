# Living AI: everything a new computer needs, in one go. May be stopped and started again: it goes on where it was.
#   install.ps1 [-Name <what she is called; נועה when left out>] [-Site <address of the site browsers come through>] [-Startup] [-Light] [-Port n] [-Distro name]
# -Light: only her mouth is drawn, on any graphics chip and without Linux; chosen by itself where there is no strong NVIDIA card.
# Port and Linux name are chosen by itself: 47900 and living-ai, or the next free ones when another copy or program has them.
# Its state is in data\setup-state.json ({step, of, title, state: working|done|failed|restart, error}); all it said is in logs\setup.log.
param([string]$Name = '', [string]$Site = '', [switch]$Startup, [switch]$Light, [int]$Port = 0, [string]$Distro = '')
if ($PSVersionTable.PSVersion.Major -eq 5) { $env:PSModulePath = "$([Environment]::GetFolderPath('MyDocuments'))\WindowsPowerShell\Modules;$env:ProgramFiles\WindowsPowerShell\Modules;$env:windir\System32\WindowsPowerShell\v1.0\Modules" }      # started from PowerShell 7 it would get the modules of that one, and they do not load here
$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.Encoding]::UTF8; $env:WSL_UTF8 = 1; $env:PYTHONUTF8 = 1
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$root = Split-Path $PSScriptRoot; Set-Location $root
New-Item -ItemType Directory -Force data, logs, models | Out-Null
$log = "$root\logs\setup.log"; $script:step = 0; $script:title = ''
$UV = '0.12.3'; $NEWER = '2026-12-25T00:00:00Z'
$steps = 'בדיקת המחשב', 'כלי התקנה', 'חלקי השרת', 'הקול והתמונה על כרטיס המסך', 'הקול והשמיעה', 'סביבה נפרדת למנוע', 'המנוע שמצייר את נועה', 'המודל של נועה', 'נועה עצמה', 'הפעלה ובדיקה'

function State($s, $e = '') {
    $j = [ordered]@{ step = $script:step; of = $steps.Count; title = $script:title; state = $s; error = "$e"; at = (Get-Date).ToString('s') } | ConvertTo-Json -Compress
    [IO.File]::WriteAllText("$root\data\setup-state.json", $j)
}
function Step { $script:title = $steps[$script:step]; $script:step++; State 'working'; $t = "[$($script:step)/$($steps.Count)] $($script:title)"; Add-Content $log "$(Get-Date -f s) $t" -Encoding UTF8; Write-Host $t }
# A program that fails stops the install; what it says goes to the log
function Run([string]$what, [scriptblock]$b) {
    $ErrorActionPreference = 'Continue'
    & $b 2>&1 | ForEach-Object { "$_" } | Out-File $log -Append -Encoding UTF8
    if ($LASTEXITCODE) { throw "$what ($LASTEXITCODE)" }
}
function Get-File($url, $to) { if (-not (Test-Path $to)) { Run "download $url" { curl.exe -fsSL --retry 5 --retry-all-errors -C - -o "$to.part" $url }; Move-Item -Force "$to.part" $to } }

if (Test-Path data\setup.json) {                     # installed before: the same place again
    $was = [IO.File]::ReadAllText("$root\data\setup.json") | ConvertFrom-Json       # as UTF-8: her name may be in Hebrew
    if (-not $Port) { $Port = $was.port }; if (-not $Distro) { $Distro = $was.distro }
    if ($was.draw -eq 'light') { $Light = $true }
    if (-not $Name) { $Name = "$($was.name)" }
}
$Name = ($Name -replace '[\x00-\x1f\\/:*?"<>|`$]', '').Trim(); if ($Name.Length -gt 40) { $Name = $Name.Substring(0, 40).Trim() }
if (-not $Name) { $Name = 'נועה' }
$steps = $steps -replace 'נועה', $Name
if (-not $Port) {
    $busy = @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | ForEach-Object LocalPort)
    # Windows keeps ranges of ports for itself (Hyper-V takes new ones at every start): nobody listens there, and still she may not. Only taking one tells.
    function Mine($p) { try { $s = New-Object Net.Sockets.Socket 'InterNetwork', 'Stream', 'Tcp'; $s.ExclusiveAddressUse = $true; $s.Bind((New-Object Net.IPEndPoint ([Net.IPAddress]::Any), $p)); $true } catch { $false } finally { if ($s) { $s.Close() } } }
    $Port = 47900, 48900, 49900, 46900 | Where-Object { $p = $_; -not (0..3 | Where-Object { $busy -contains ($p + $_) -or -not (Mine ($p + $_)) }) } | Select-Object -First 1      # the ports the phone's app looks at
    if (-not $Port) { State 'failed' 'no free port: 47900, 48900, 49900 and 46900 are all taken'; Write-Host 'נעצר: אין פורט פנוי (47900, 48900, 49900 ו-46900 תפוסים).'; exit 1 }
}
if (-not $Distro) {                                  # a Linux of that name that lives elsewhere is another copy's
    $all = @{}; Get-ChildItem HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss -ErrorAction SilentlyContinue | Get-ItemProperty | Where-Object DistributionName | ForEach-Object { $all[$_.DistributionName] = "$($_.BasePath)" -replace '^\\\\\?\\', '' }
    $Distro = 'living-ai', 'living-ai-2', 'living-ai-3' | Where-Object { -not $all.ContainsKey($_) -or $all[$_] -eq "$root\engine-$_" } | Select-Object -First 1
}

try {
    # 1
    Step
    $c = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File setup\check.ps1 | ConvertFrom-Json
    if (-not $c.ok) { throw "missing: $($c.missing -join ', ')" }
    if ($c.draw -eq 'light') { $Light = $true }
    if ($Light) { $steps = 'בדיקת המחשב', 'כלי התקנה', 'חלקי השרת', 'המנוע הקל שמצייר את נועה', 'הקול והשמיעה', 'המודל של נועה', 'נועה עצמה', 'הפעלה ובדיקה'; $steps = $steps -replace 'נועה', $Name }
    if (-not $Light -and -not $c.wsl) {
        Start-Process wsl.exe -ArgumentList '--install', '--no-distribution' -Verb RunAs -Wait
        & wsl.exe --version 2>$null | Out-Null
        if ($LASTEXITCODE) { State 'restart'; Write-Host 'צריך להפעיל את המחשב מחדש, ואז להריץ שוב.'; exit 3 }
    }
    # 2
    Step
    New-Item -ItemType Directory -Force tools | Out-Null
    if (-not (Test-Path tools\uv.exe)) {
        Get-File "https://github.com/astral-sh/uv/releases/download/$UV/uv-x86_64-pc-windows-msvc.zip" "$root\tools\uv.zip"
        Expand-Archive -Force tools\uv.zip tools; Remove-Item tools\uv.zip
    }
    $u = "$root\tools\uv.exe"; $env:UV_PYTHON_INSTALL_DIR = "$root\tools\python"; $env:UV_CACHE_DIR = "$root\tools\cache"; $env:UV_LINK_MODE = 'hardlink'
    # 3
    Step
    if (-not (Test-Path .venv\Scripts\python.exe)) { Run 'python' { & $u venv --python-preference only-managed --python 3.12 .venv } }
    $env:LIVING_AI_PORT = $Port                     # now, while the person who agreed is still here; a "no" does not stop the install
    Add-Content $log "phone: $(& "$root\scripts\allow.ps1")" -Encoding UTF8
    Run 'packages' { & $u pip install --python .venv\Scripts\python.exe --exclude-newer $NEWER -r setup\requirements-pc.txt }
    $py = "$root\.venv\Scripts\python.exe"
    # 4
    Step
    if ($Light) {
        if (-not (Test-Path .venv-light\Scripts\python.exe)) { Run 'python' { & $u venv --python-preference only-managed --python 3.12 .venv-light } }
        Run 'light drawing' { & $u pip install --python .venv-light\Scripts\python.exe --exclude-newer $NEWER 'onnxruntime-directml==1.24.4' 'opencv-python-headless==5.1.0.95' 'numpy==2.5.5' }
    } else {
    if (-not (Test-Path .venv-gpu\Scripts\python.exe)) { Run 'python' { & $u venv --python-preference only-managed --python 3.12 .venv-gpu } }
    Run 'speech on the card' { & $u pip install --python .venv-gpu\Scripts\python.exe --exclude-newer $NEWER 'onnxruntime-gpu[cuda,cudnn]==1.29.0' 'numpy==2.5.5' }
    if (-not (Test-Path .venv-vfx\Scripts\python.exe)) { Run 'python' { & $u venv --python-preference only-managed --python 3.12 .venv-vfx } }
    Run 'sharp pictures' { & $u pip install --python .venv-vfx\Scripts\python.exe 'nvidia-vfx==0.2.1.0' 'cupy-cuda12x[ctk]==14.3.0' 'opencv-python-headless==5.1.0.95' 'numpy==2.5.5' --extra-index-url https://pypi.nvidia.com/ --index-strategy unsafe-best-match }
    }
    # 5
    Step
    $models = Get-Content setup\models.json -Raw | ConvertFrom-Json
    foreach ($m in $models | Where-Object { $_.to -notlike 'engine/*' }) { $f = $m.files; Run "model $($m.repo)" { & $py scripts\fetch.py $m.to "$($m.repo)@$($m.rev)" @f } }
    # 6
    Step
    if ($Light) {                                    # nobody publishes them in the form that runs here: made once, then what they were made with goes
        if (-not ((Test-Path models\light\mouth.onnx) -and (Test-Path models\light\hear.onnx))) {
            New-Item -ItemType Directory -Force tools\light | Out-Null
            Get-File 'https://github.com/honwee/mynah/archive/df6b80f97e137359a7dace46898a8f5b900ea700.tar.gz' "$root\tools\light\mynah.tar.gz"
            Get-File 'https://github.com/honwee/mynah/releases/download/v0.1.0/wav2lipls-256.pth' "$root\tools\light\wav2lipls-256.pth"
            if ((Get-FileHash tools\light\wav2lipls-256.pth).Hash -ne 'DCD016AE8C6D1F47FF3A104EE3220CCCE30F1419CB10FED88A1CD981BDF3E6D4') { Remove-Item tools\light\wav2lipls-256.pth; throw 'the light model came damaged' }
            Run 'model hubert' { & $py scripts\fetch.py tools\light\hubert 'facebook/hubert-large-ls960-ft@ece5fabbf034c1073acae96d5401b25be96709d8' config.json pytorch_model.bin }
            if (-not (Test-Path tools\light\venv\Scripts\python.exe)) { Run 'python' { & $u venv --python-preference only-managed --python 3.12 tools\light\venv } }
            Run 'converter' { & $u pip install --python tools\light\venv\Scripts\python.exe --exclude-newer $NEWER --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match 'torch==2.7.1+cpu' 'transformers==4.57.3' 'onnx==1.19.1' 'onnxconverter-common==1.16.0' 'einops==0.8.1' 'numpy<2.4' }
            Run 'light models' { & tools\light\venv\Scripts\python.exe -X utf8 -W ignore setup\light_models.py tools\light models\light }
        }
        Remove-Item -Recurse -Force tools\light -ErrorAction SilentlyContinue
    } else {
    $have = (& wsl.exe --list --quiet 2>$null) -split "`r?`n" | ForEach-Object { $_.Trim() }
    if ($have -notcontains $Distro) {
        Get-File 'https://cloud-images.ubuntu.com/wsl/releases/24.04/current/ubuntu-noble-wsl-amd64-wsl.rootfs.tar.gz' "$root\tools\linux.tar.gz"
        New-Item -ItemType Directory -Force "engine-$Distro" | Out-Null
        Run 'linux' { wsl.exe --import $Distro "$root\engine-$Distro" "$root\tools\linux.tar.gz" --version 2 }
        Remove-Item tools\linux.tar.gz
    }
    $lin = (& wsl.exe -d $Distro -- wslpath -a ($root -replace '\\', '/')).Trim()
    # 7
    Step
    Run 'engine' { wsl.exe -d $Distro -- bash "$lin/setup/engine.sh" $lin $UV }
    # 8
    Step
    foreach ($m in $models | Where-Object { $_.to -like 'engine/*' }) {
        $files = ($m.files | ForEach-Object { "'$_'" }) -join ' '
        Run "model $($m.repo)" { wsl.exe -d $Distro -- bash -c "cd ~/living-ai && venv-avatar/bin/python '$lin/scripts/fetch.py' '$($m.to -replace '^engine/', '')' '$($m.repo)@$($m.rev)' $files" }
    }
    }
    # 9 (7 in the light way)
    Step
    [IO.File]::WriteAllText("$root\data\setup.json", (@{ distro = $Distro; port = $Port; draw = $(if ($Light) { 'light' } else { 'full' }); name = $Name } | ConvertTo-Json -Compress))
    if (-not (Test-Path data\agenthub.json)) { [IO.File]::WriteAllText("$root\data\agenthub.json", '{"line": true, "mcp": true, "any": true}') }      # which bot: scripts\agenthub_mcp.py --join
    if (-not $Site -and (Test-Path setup\site.json) -and -not (Test-Path data\site.json)) { $Site = (Get-Content setup\site.json -Raw | ConvertFrom-Json).url }
    if ($Site) { [IO.File]::WriteAllText("$root\data\site.json", (@{ url = $Site.TrimEnd('/') } | ConvertTo-Json -Compress)) }
    Run 'Noa' { if ($Light) { & $py setup\noa.py light } else { & $py setup\noa.py } }
    # 10
    Step
    # Not through Run: she would hold its pipe for as long as she lives, and it would wait for her
    $p = Start-Process powershell.exe -WindowStyle Hidden -PassThru -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$root\scripts\start.ps1`"", '-quiet'
    $null = $p.Handle; $p.WaitForExit()
    if ($p.ExitCode) { throw "start ($($p.ExitCode)): $((Get-Content logs\err.txt -Tail 3 -ErrorAction SilentlyContinue) -join ' ')" }
    Run 'test' { & $py setup\selftest.py }
    function Link($folder, $more) {                     # one that is there and is not ours stays
        $to = "$([Environment]::GetFolderPath($folder))\$Name.lnk"; $tmp = "$root\data\noa.lnk"      # the shell cannot save a Hebrew name on an English Windows: a plain name first
        Remove-Item $tmp -Force -ErrorAction SilentlyContinue
        if (Test-Path -LiteralPath $to) { Copy-Item -LiteralPath $to $tmp }
        $sh = (New-Object -ComObject WScript.Shell).CreateShortcut($tmp)
        if ($sh.TargetPath -and $sh.WorkingDirectory -ne $root) { Remove-Item $tmp -Force; return }
        $sh.TargetPath = 'powershell.exe'; $sh.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$root\scripts\start.ps1`"$more"; $sh.WorkingDirectory = $root; $sh.Save()
        Move-Item -Force -LiteralPath $tmp $to
    }
    try { Link 'Desktop' ''; if ($Startup) { Link 'Startup' ' -quiet' } } catch { Add-Content $log "shortcut: $($_.Exception.Message)" -Encoding UTF8 }     # she works without it
    State 'done'; Write-Host 'מוכן.'
} catch {
    State 'failed' $_.Exception.Message
    Add-Content $log "FAILED $($_.Exception.Message)" -Encoding UTF8
    Write-Host "נעצר: $($_.Exception.Message)"; exit 1
}
