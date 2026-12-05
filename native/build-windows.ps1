# Run in an x64 Visual Studio Developer PowerShell with C++ tools installed.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
cl.exe /nologo /O1 /GS- /c /Fo:native\launcher.obj native\launcher.c
if ($LASTEXITCODE) { throw 'Compilation failed' }
link.exe /nologo /subsystem:windows /entry:entry /nodefaultlib /out:Fizgig.exe native\launcher.obj kernel32.lib user32.lib
if ($LASTEXITCODE) { throw 'Link failed' }
Remove-Item native\launcher.obj
