# Uses the window of a program the way a person does, for scripts/test_window.mjs.
# window_acts.ps1 PID ACT...: hold:SCANCODE:MS (0x100 more for an extended key) tap:SCANCODE click mouse:DX:DY wait:MS size:WxH picture:FILE close
param([int]$id, [Parameter(ValueFromRemainingArguments)][string[]]$acts)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System; using System.Runtime.InteropServices;
public static class Win {
  [StructLayout(LayoutKind.Sequential)] public struct Rect { public int L, T, R, B; }
  [StructLayout(LayoutKind.Sequential)] public struct Point { public int X, Y; }
  [StructLayout(LayoutKind.Sequential)] struct Mouse { public int dx, dy; public uint data, flags, time; public IntPtr extra; }
  [StructLayout(LayoutKind.Sequential)] struct Key { public ushort vk, scan; public uint flags, time; public IntPtr extra; }
  [StructLayout(LayoutKind.Explicit)] struct Any { [FieldOffset(0)] public Mouse m; [FieldOffset(0)] public Key k; }
  [StructLayout(LayoutKind.Sequential)] struct Input { public uint type; public Any u; }
  [DllImport("user32.dll", SetLastError = true)] static extern uint SendInput(uint n, Input[] i, int size);
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
  [DllImport("user32.dll")] public static extern bool GetClientRect(IntPtr w, out Rect r);
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr w, out Rect r);
  [DllImport("user32.dll")] public static extern bool ClientToScreen(IntPtr w, ref Point p);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr w);
  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
  [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
  [DllImport("user32.dll")] public static extern bool PostMessageW(IntPtr w, uint m, IntPtr a, IntPtr b);
  [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr w, IntPtr a, int x, int y, int cx, int cy, uint f);
  static void Send(Input i) { if (SendInput(1, new[] { i }, Marshal.SizeOf(typeof(Input))) != 1) throw new Exception("SendInput was refused"); }
  public static void Press(ushort scan, bool up) { var i = new Input { type = 1 }; i.u.k = new Key { scan = (ushort)(scan & 0xFF), flags = 8u | (scan > 0xFF ? 1u : 0u) | (up ? 2u : 0u) }; Send(i); }
  public static void Move(int dx, int dy, uint flags) { var i = new Input(); i.u.m = new Mouse { dx = dx, dy = dy, flags = flags }; Send(i); }
}
"@
[void][Win]::SetProcessDPIAware()
$p = Get-Process -Id $id
for ($i = 0; $i -lt 300 -and $p.MainWindowHandle -eq 0; $i++) { Start-Sleep -Milliseconds 100; $p.Refresh(); if ($p.HasExited) { throw "the game ended before it opened a window" } }
$w = $p.MainWindowHandle
if ($w -eq 0) { throw "the game opened no window" }
Start-Sleep -Milliseconds 700
$r = New-Object Win+Rect; $o = New-Object Win+Rect; $at = New-Object Win+Point
[void][Win]::SetWindowPos($w, [IntPtr](-1), 0, 0, 0, 0, 0x13) # above every other window, so that clicks and pictures meet the game
[void][Win]::SetForegroundWindow($w)
# Windows does not let every program put a window in front: then click its title, as a person would. A game that is
# drawn without a graphics card may take a second or two to answer.
for ($i = 0; $i -lt 40 -and [Win]::GetForegroundWindow() -ne $w; $i++) {
  if ($i % 20 -eq 10) {
    [void][Win]::GetWindowRect($w, [ref]$o)
    [void][Win]::SetCursorPos($o.L + 120, $o.T + 12)
    [Win]::Move(0, 0, 2); [Win]::Move(0, 0, 4)
  }
  Start-Sleep -Milliseconds 250
}
if ([Win]::GetForegroundWindow() -ne $w) {
  $front = Get-Process | Where-Object { $_.MainWindowHandle -eq [Win]::GetForegroundWindow() } | Select-Object -First 1
  throw "the window of the game '$($p.MainWindowTitle)' is not in front but '$($front.ProcessName)' '$($front.MainWindowTitle)'"
}
foreach ($act in $acts) {
  $name, $rest = $act -split ":", 2
  switch ($name) {
    "wait" { Start-Sleep -Milliseconds ([int]$rest) }
    "hold" { $k, $ms = $rest -split ":"; [Win]::Press([uint16]$k, $false); Start-Sleep -Milliseconds ([int]$ms); [Win]::Press([uint16]$k, $true) }
    "tap" { [Win]::Press([uint16]$rest, $false); [Win]::Press([uint16]$rest, $true) }
    "click" { [Win]::Move(0, 0, 2); [Win]::Move(0, 0, 4) }
    "mouse" { $x, $y = $rest -split ":"; [Win]::Move([int]$x, [int]$y, 1) }
    "size" {
      $cx, $cy = $rest -split "x"
      [void][Win]::GetClientRect($w, [ref]$r); [void][Win]::GetWindowRect($w, [ref]$o)
      [void][Win]::SetWindowPos($w, [IntPtr]::Zero, 0, 0, [int]$cx + ($o.R - $o.L) - $r.R, [int]$cy + ($o.B - $o.T) - $r.B, 0x14)
    }
    "picture" {
      [void][Win]::GetClientRect($w, [ref]$r); $at.X = 0; $at.Y = 0; [void][Win]::ClientToScreen($w, [ref]$at)
      $b = New-Object System.Drawing.Bitmap $r.R, $r.B
      [System.Drawing.Graphics]::FromImage($b).CopyFromScreen($at.X, $at.Y, 0, 0, $b.Size)
      $b.Save($rest, [System.Drawing.Imaging.ImageFormat]::Png)
    }
    "close" { [void][Win]::PostMessageW($w, 0x10, [IntPtr]::Zero, [IntPtr]::Zero) }
    default { throw "unknown act $act" }
  }
}
