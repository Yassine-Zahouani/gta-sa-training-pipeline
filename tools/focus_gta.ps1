# Bring the GTA San Andreas window to the front (the game pauses when it loses focus).
Add-Type @"
using System; using System.Runtime.InteropServices;
public class W { [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
 [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int c);
 [DllImport("user32.dll")] public static extern void keybd_event(byte k, byte s, uint f, UIntPtr e); }
"@
$p = Get-Process gta_sa -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $p) { Write-Output "GTA not running"; exit 1 }
$h = $p.MainWindowHandle
[W]::keybd_event(0x12, 0, 0, [UIntPtr]::Zero); [W]::keybd_event(0x12, 0, 2, [UIntPtr]::Zero)
[W]::ShowWindow($h, 9) | Out-Null
if ([W]::SetForegroundWindow($h)) { Write-Output "GTA focused" } else { Write-Output "focus failed" }

# If the perception log hasn't moved for 4 s the game is on its pause menu: Esc resumes it.
$game = if ($env:GTA_DIR) { $env:GTA_DIR } else { 'D:\games\GTA San Andreas' }
$log = Join-Path $game 'cleo_redux.log'
Start-Sleep -Milliseconds 1500
for ($i = 0; $i -lt 3; $i++) {
    $age = ((Get-Date) - (Get-Item $log).LastWriteTime).TotalSeconds
    if ($age -lt 4) { break }
    Write-Output "game looks paused (log idle $([int]$age) s): pressing Esc"
    [W]::SetForegroundWindow($h) | Out-Null
    [W]::keybd_event(0x1B, 0x01, 0, [UIntPtr]::Zero); Start-Sleep -Milliseconds 120
    [W]::keybd_event(0x1B, 0x01, 2, [UIntPtr]::Zero); Start-Sleep 4
}
