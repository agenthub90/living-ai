# What this computer has of what Living AI needs, how she would run on it, and a score. Changes nothing and needs nothing but Windows itself,
# so it can run before anything is downloaded. Prints one line of JSON; "ok" is false when something in "missing" stops the install.
#   check.ps1 [-Root <where she is or will be installed>] [-Show] [-Card 'name,MiB,driver' | -Card none]
# -Show prints it for a person instead; -Card answers for another graphics card than the one here (what would a computer with that card get).
param([string]$Root = '', [switch]$Show, [string]$Card = '')
if ($PSVersionTable.PSVersion.Major -eq 5) { $env:PSModulePath = "$([Environment]::GetFolderPath('MyDocuments'))\WindowsPowerShell\Modules;$env:ProgramFiles\WindowsPowerShell\Modules;$env:windir\System32\WindowsPowerShell\v1.0\Modules" }      # started from PowerShell 7 it would get the modules of that one, and they do not load here
$ErrorActionPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$here = "$PSScriptRoot"                                                          # empty when it runs straight from the web, before anything is downloaded
if (-not $Root) { $Root = if ($here -and (Split-Path $here -Leaf) -eq 'setup') { Split-Path $here } else { "$env:LOCALAPPDATA\LivingAI\living-ai" } }
# What each way of drawing her needs. The same numbers are in README.md and in the template's details.
$NEED = @{ full = @{ ram = 16; disk = 35; vram = 12; driver = 570 }; light = @{ ram = 8; disk = 15 } }
$MEASURED = 'RTX 5090 Laptop'                                                   # the only card she was measured on (0.5 s of work for each second of picture)
$STRONG = 'RTX\s*(4080|4090|5080|5090|3090|4070 Ti SUPER|5070 Ti|A5000|A6000|[56]000 Ada)'      # as strong as that one or near it; none of them measured
$missing = @(); $notes = @(); $rows = New-Object System.Collections.ArrayList     # a list, not $script:rows: run from the web there is no script, and the rows went elsewhere
function Row($what, $have, $need, $good) { [void]$rows.Add([ordered]@{ what = $what; have = "$have"; need = "$need"; ok = [bool]$good }) }

$gpu = if ($Card -eq 'none') { $null } elseif ($Card) { $Card } else { & nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits 2>$null | Sort-Object { [int](($_ -split ',')[1]) } -Descending | Select-Object -First 1 }
$name, $mem, $driver = if ($gpu) { ($gpu -split ',').Trim() } else { $null, 0, $null }
$chip = if ($Card) { $name } else { (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -notmatch 'Basic|Remote|Virtual|Parsec|Meta' } | Select-Object -First 1).Name }
if (-not $gpu) { $missing += 'gpu' }                                            # an NVIDIA card draws her
elseif ([int]$mem -lt 11000 -or $name -notmatch 'RTX') { $missing += 'gpu_small' }
elseif ([int]($driver -split '\.')[0] -lt $NEED.full.driver) { $missing += 'gpu_driver' }
$light = [bool]$missing                                                         # without such a card only her mouth is drawn, on whatever graphics chip there is
$notes += $missing; $missing = @()
$n = $NEED[$(if ($light) { 'light' } else { 'full' })]
if ($light) { Row 'כרטיס מסך' $(if ($name) { "$name, $([math]::Round($mem / 1024)) ג'יגה" } elseif ($chip) { $chip } else { 'לא נמצא' }) "לציור מלא: NVIDIA RTX עם $($NEED.full.vram) ג'יגה ומעלה. למצב הקל: כל שבב גרפי" $true }
else { Row 'כרטיס מסך' "$name, $([math]::Round($mem / 1024)) ג'יגה" "NVIDIA RTX עם $($NEED.full.vram) ג'יגה ומעלה" $true; Row 'דרייבר של NVIDIA' $driver "$($NEED.full.driver) ומעלה" $true }
if ($notes -contains 'gpu_driver') { Row 'דרייבר של NVIDIA' $driver "$($NEED.full.driver) ומעלה, לציור מלא" $false }

$build = [Environment]::OSVersion.Version.Build
if ($build -lt 19045) { $missing += 'windows' }
Row 'Windows' "build $build" 'Windows 10 22H2 (19045) או Windows 11' ($build -ge 19045)
$x64 = [Environment]::Is64BitOperatingSystem -and $env:PROCESSOR_ARCHITECTURE -ne 'ARM64'
if (-not $x64) { $missing += 'cpu' }
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$threads = [int]$cpu.NumberOfLogicalProcessors
Row 'מעבד' "$("$($cpu.Name)".Trim()), $threads ליבות לוגיות" 'Intel או AMD של 64 סיביות' $x64
$drive = (Split-Path $Root -Qualifier).TrimEnd(':')
$free = [math]::Round((Get-PSDrive $drive).Free / 1GB)
$done = Test-Path "$Root\data\setup.json"
if ($free -lt $n.disk -and -not $done) { $missing += 'disk' }
Row "מקום פנוי בכונן $drive" "$free ג'יגה" "$($n.disk) ג'יגה" ($free -ge $n.disk -or $done)
$cs = Get-CimInstance Win32_ComputerSystem; $ram = [math]::Round($cs.TotalPhysicalMemory / 1GB)
if ($ram -lt $n.ram - 1) { $missing += 'ram' }                                  # a computer sold with 16 reports a little less
Row 'זיכרון' "$ram ג'יגה" "$($n.ram) ג'יגה" ($ram -ge $n.ram - 1)
$env:WSL_UTF8 = 1
& wsl.exe --version 2>$null | Out-Null; $wsl = $LASTEXITCODE -eq 0
if (-not $wsl -and -not $light) { $notes += 'wsl' }                             # the installer turns it on; Windows starts again once
if (-not $light) {
    $virt = $cs.HypervisorPresent -or $cpu.VirtualizationFirmwareEnabled
    if (-not $virt) { $missing += 'virtualization' }
    Row 'Virtualization' $(if ($virt) { 'פועל' } else { 'כבוי' }) 'פועל ב-BIOS (בשביל Linux של Windows)' $virt
}
$hub = Test-Path "$env:USERPROFILE\AgentHub"
Row 'Agent Hub' $(if ($hub) { 'מותקן' } else { 'לא נמצא' }) 'מותקן, עם מנוי Claude מחובר' $hub

# The score: what she would be like here, not a promise. Only one computer was measured, and the answer says so.
$ok = -not $missing
$draw = if ($light) { 'light' } else { 'full' }
$same = $name -match $MEASURED; $strong = $same -or $name -match $STRONG
if (-not $ok) { $score = 0; $grade = 'לא מתאים' }
elseif ($light) {
    $score = 40 + $(if ($name) { 10 } else { 0 }) + $(if ($threads -ge 8) { 5 } else { 0 }) + $(if ($ram -ge 16) { 5 } else { 0 }); $grade = 'בסיסי'
} else {
    $score = $(if ($same) { 85 } elseif ($strong) { 80 } else { 65 }) + $(if ([int]$mem -ge 15000) { 5 } else { 0 }) + $(if ([int]$mem -ge 23000) { 5 } else { 0 }) + $(if ($ram -ge 31) { 3 } else { 0 }) + $(if ($threads -ge 16) { 2 } else { 0 })
    $grade = if ($strong) { 'מצוין' } else { 'טוב' }
}
$how = if (-not $ok) { 'המחשב הזה לא יכול להריץ אותה. מה שחסר מסומן למטה.' }
elseif ($notes -contains 'gpu_driver') { "הכרטיס הזה מתאים לציור מלא, אבל הדרייבר שלו ישן ($driver). כדאי לעדכן אותו מאתר NVIDIA לגרסה $($NEED.full.driver) ומעלה ולבדוק שוב. בלי עדכון היא תותקן במצב הקל: רק הפה מצויר, בלי תנועות ידיים." }
elseif ($light) { "מצב קל: רק הפה שלה מצויר בזמן אמת, לתוך תמונות מוכנות שלה, בלי תנועות ידיים ובלי Linux. מתאים למחשב בלי כרטיס NVIDIA חזק. נמדד רק על מחשב חזק (שבב מובנה של Intel: 0.7 שניות עבודה לכל שנייה של תמונה), ולכן במחשב חלש התמונה עלולה להיתקע." }
elseif ($same) { 'ציור מלא: כל הפנים נוצרות בזמן אמת בכרטיס המסך, בחדות גבוהה ועם תנועות ידיים. זה הכרטיס שעליו היא נמדדה: חצי שנייה של עבודה לכל שנייה של תמונה, ותשובה מתחילה אחרי כשנייה וחצי.' }
elseif ($strong) { "ציור מלא: כל הפנים נוצרות בזמן אמת בכרטיס המסך, בחדות גבוהה ועם תנועות ידיים. הכרטיס הזה קרוב בכוחו לזה שעליו היא נמדדה ($MEASURED), אבל הוא עצמו לא נמדד. ההתקנה מסתיימת במדידה אמיתית." }
else { "ציור מלא, אבל הכרטיס הזה חלש מזה שעליו היא נמדדה ($MEASURED) ולא נמדד בעצמו: ייתכן שהתמונה תהיה פחות חדה, כי המנוע מקטין אותה לבד כשהוא לא עומד בקצב. ההתקנה מסתיימת במדידה אמיתית." }
$r = [ordered]@{ ok = $ok; score = $score; grade = $grade; how = $how; missing = $missing; notes = $notes; draw = $draw; measured = [bool]$same; needs = $rows
    gpu = $name; gpu_mb = [int]$mem; driver = $driver; chip = $chip; cpu = "$("$($cpu.Name)".Trim())"; threads = $threads; free_gb = $free; ram_gb = $ram; windows = $build; wsl = $wsl; agent_hub = $hub; installed = $done
    download_gb = $(if ($light) { $null } else { 15 }); disk_gb = $(if ($light) { 6 } else { 26 }) }     # the light way: 5.7 on the disk when it is done; what it downloads on the way was not measured
if ($Show) {
    "ציון: $score מתוך 100 ($grade)"; $how; ''
    foreach ($x in $rows) { "$(if ($x.ok) { '[v]' } else { '[x]' }) $($x.what): $($x.have)   (צריך: $($x.need))" }
} else { $r | ConvertTo-Json -Compress -Depth 4 }
if (-not $ok) { exit 1 }
