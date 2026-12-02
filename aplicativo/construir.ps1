# Construye la app en Windows: ejecutable (PyInstaller) -> instalador (Inno Setup).
#
# Antes: asegúrate de tener modelo\modelo_trafico.joblib exportado desde el cuaderno.
#
# Uso (PowerShell, desde la raíz del aplicativo):
#     powershell -ExecutionPolicy Bypass -File construir.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path "modelo\modelo_trafico.joblib")) {
    Write-Host "Falta modelo\modelo_trafico.joblib: ejecuta primero el cuaderno en Colab y descomprime paquete_modelo_aplicativo.zip" -ForegroundColor Red
    exit 1
}
if (-not (Test-Path "assets\icono.ico")) {
    Write-Host "Falta assets\icono.ico (lo necesitan el .exe y el instalador)." -ForegroundColor Red
    exit 1
}

Write-Host "`n[1/2] Creando el ejecutable con PyInstaller..." -ForegroundColor Cyan
uv run pyinstaller MonitorTrafico.spec --noconfirm
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "`n[2/2] Creando el instalador con Inno Setup..." -ForegroundColor Cyan
$iscc = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $iscc) {
    Write-Host "No encontré Inno Setup 6. Instálalo desde https://jrsoftware.org/isdl.php" -ForegroundColor Yellow
    Write-Host "o abre instalador\MonitorTrafico.iss y presiona Compile." -ForegroundColor Yellow
    exit 1
}
& $iscc "instalador\MonitorTrafico.iss"
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "`nListo: instalador\salida\" -ForegroundColor Green
