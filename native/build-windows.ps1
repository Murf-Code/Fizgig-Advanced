# Run in an x64 Visual Studio Developer PowerShell with C++ tools installed.
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    cl.exe /nologo /O1 /GS- /c /Fo:native\launcher.obj native\launcher.c
    if ($LASTEXITCODE) { throw 'Compilation failed' }
    Push-Location native
    try {
        rc.exe /nologo /fo launcher.res launcher.rc
        if ($LASTEXITCODE) { throw 'Icon resource compilation failed' }
    } finally { Pop-Location }
    link.exe /nologo /subsystem:windows /entry:entry /nodefaultlib /out:Fizgig.exe native\launcher.obj native\launcher.res kernel32.lib user32.lib
    if ($LASTEXITCODE) { throw 'Link failed' }
} finally {
    Remove-Item native\launcher.obj,native\launcher.res -ErrorAction SilentlyContinue
    Pop-Location
}
