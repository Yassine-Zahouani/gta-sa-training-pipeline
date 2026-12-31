# Demo: the trained driving model drives in GTA San Andreas, with traffic and traffic lights.
#
#   .\demo_drive.ps1                  # the show drive: two fixed routes, checked in the game beforehand (~3 min)
#   .\demo_drive.ps1 -Mode lights     # 6 short drives at random traffic lights (start points reserved for testing)
#   .\demo_drive.ps1 -Mode roads      # 6 short drives on random roads (start points reserved for testing)
#   .\demo_drive.ps1 -Cars 18         # heavier traffic (6, 12 or 18 cars around the car)
#   .\demo_drive.ps1 -Drives 3        # drive more than once
#   .\demo_drive.ps1 -GameDir "C:/Games/GTA San Andreas"   # where the game is installed (or set GTA_DIR)
#
# Before you start: open the game, begin a new game and wait until the character stands in the
# alley. Use an ADMINISTRATOR PowerShell (the game runs as administrator). The script
# brings the game to the front; do not click
# another window while it drives, the game pauses. Ctrl+C in this window stops the drive.
param(
    [ValidateSet("show", "lights", "roads")] [string]$Mode = "show",
    [ValidateSet(6, 12, 18)] [int]$Cars = 12,
    [int]$Drives = 0,
    [int]$Seconds = 0,
    [switch]$Save,          # keep a recording of the drive (reports/logs/hd_game/show/)
    [string]$GameDir = $(if ($env:GTA_DIR) { $env:GTA_DIR } else { "D:/games/GTA San Andreas" })
)
Set-Location $PSScriptRoot
$env:GTA_DIR = $GameDir
# The show routes (start point x,y,z and the next point of the road), driven one after the other.
$ShowStarts = @("2081.6,-1384.2,22.8,2098.2,-1384.1", "1849.2,-1180.8,22.6,1849.2,-1193.6")

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host "Please open PowerShell with 'Run as administrator' and start this again."; exit 1 }
$game = Get-Process gta_sa -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $game) { Write-Host "GTA San Andreas is not running. Open it, begin a new game, then start this again."; exit 1 }

Write-Host "Bringing the game to the front ..."
powershell -NoProfile -ExecutionPolicy Bypass -File tools/focus_gta.ps1 | Out-Null
$env:PYTHONPATH = "."; $env:PYTHONUNBUFFERED = "1"; $env:OMP_NUM_THREADS = "1"; $env:KMP_BLOCKTIME = "0"
$py = ".venv\Scripts\python.exe"
& $py tools/camera_alive.py 3 | Out-Null
if ($LASTEXITCODE -ne 0) { Write-Host "The game is not drawing (pause menu?). Click Resume in the game, then start this again."; exit 1 }

$run = @("-W", "ignore", "-m", "src.gta_sa.teacher_drive", "--log", "$GameDir/cleo_redux.log", "--enabled",
         "--driver", "policy", "--model", "models/dagger/hd_3_latest.zip", "--deterministic",
         "--map-lights", "--brake-steer", "--lidar-gap", "--bend-speed", "--max-speed", "10",
         "--traffic", "--traffic-cars", "$Cars",
         "--light-detector", "models/light_detector_v7_bumper.pt",
         "--lane-detector", "models/lane_detector_b2_bumper.pt",
         "--junction-detector", "models/junction_detector_v4.pt")
if ($Save) { $run += @("--out", "reports/logs/hd_game/show/heldout_demo_$(Get-Date -Format yyyyMMdd_HHmmss).npz") }
else { $run += "--no-save" }
if ($Mode -eq "show") {
    if ($Drives -le 0) { $Drives = $ShowStarts.Count }
    if ($Seconds -le 0) { $Seconds = 90 }
    $run += @("--start") + $ShowStarts
} else {
    if ($Drives -le 0) { $Drives = 6 }
    if ($Seconds -le 0) { $Seconds = 35 }
    if ($Mode -eq "lights") { $run += @("--light-spawns", "heldout") } else { $run += @("--road-spawns", "heldout") }
}
$run += @("--episodes", "$Drives", "--max-steps", "$([int]($Seconds * 11.5))")

Write-Host "The AI is driving: $Drives drive(s) of about $Seconds s, $Cars cars around it. Do not click away from the game."
Write-Host "Loading the AI takes a few seconds; the car then appears on the road by itself. Ctrl+C here stops it."
$done = 0; $green = 0; $amber = 0; $red = 0; $last = @()
& $py @run 2>&1 | ForEach-Object {
    $line = "$_"; $last = @($last + $line | Select-Object -Last 8)
    if ($line -match '^\[ep (\d+)\] \S+ (\S+) .*green (\d+), amber (\d+), RED (\d+)') {
        $end = @{ max_steps = "finished"; road_end = "finished at the end of the road"; offroad = "left the road";
                  collision = "hit something"; stuck = "stood still too long" }[$Matches[2]]
        if (-not $end) { $end = $Matches[2] }
        $done++; $green += [int]$Matches[3]; $amber += [int]$Matches[4]; $red += [int]$Matches[5]
        Write-Host ("Drive {0}: {1}. Lights crossed: {2} on green, {3} on amber, {4} on red." -f `
                    $Matches[1], $end, $Matches[3], $Matches[4], $Matches[5])
    } elseif ($line -match 'Error|Traceback') { Write-Host $line }
}
if ($done -eq 0) {
    Write-Host "No drive was completed. The last messages were:"
    $last | ForEach-Object { Write-Host "  $_" }
    Write-Host "Check that the game is in front and not paused, then start this again."
    exit 1
}
Write-Host ("Done: {0} drive(s). Lights crossed: {1} on green, {2} on amber, {3} on red." -f $done, $green, $amber, $red)
