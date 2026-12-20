# Start or resume the default V3 series. The trainer rejects concurrent launches.
$ErrorActionPreference = 'Stop'
$interpreter = 'D:\100_research\110_tools\Anaconda\envs\pytorch\python.exe'
$project = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$folder = Join-Path $project 'data\thermal_v3'
$flag = Join-Path $folder 'PAUSE'
if (Test-Path -LiteralPath $flag) {
    throw 'PAUSE is present. Rename that marker to continue training.'
}
$label = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$process = Start-Process -FilePath $interpreter -WorkingDirectory $project -WindowStyle Hidden -ArgumentList @('-I','-S','-X','utf8','-B','-u','mbgn_real/thermal_v3/launch.py') -RedirectStandardOutput (Join-Path $folder "train_$label.log") -RedirectStandardError (Join-Path $folder "train_$label.err") -PassThru
Write-Output "V3 process $($process.Id). Monitor data\thermal_v3\dashboard.html and train_$label.err."
$process.WaitForExit()
if ($process.ExitCode -ne 0) { Get-Content -LiteralPath (Join-Path $folder "train_$label.err") -Tail 20 }
