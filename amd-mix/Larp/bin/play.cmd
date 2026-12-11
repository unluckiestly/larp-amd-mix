@echo off
rem Shared launcher for the amd-mix package. Usage: play.cmd series-s|series-x [dred]
setlocal
set "LARP_ROOT=%~dp0.."
for %%i in ("%LARP_ROOT%") do set "LARP_ROOT=%%~fi"
set "CONSOLE=%~1"
if "%CONSOLE%"=="" set "CONSOLE=series-s"

if not exist "%LARP_ROOT%\game-dir.txt" (
    echo ERROR: game-dir.txt not found. Run 1-Select-Game-Folder.bat first.
    pause
    exit /b 1
)
rem game-dir.txt is UTF-8: read it with code page 65001, then restore.
set "OLD_CP="
for /f "tokens=2 delims=:." %%c in ('chcp') do set /a "OLD_CP=%%c"
chcp 65001 >nul
set /p "LARP_GAME_DIR="<"%LARP_ROOT%\game-dir.txt"
if defined OLD_CP chcp %OLD_CP% >nul
set "LARP_GAME_DIR=%LARP_GAME_DIR:"=%"
if "%LARP_GAME_DIR:~-1%"=="\" set "LARP_GAME_DIR=%LARP_GAME_DIR:~0,-1%"
set "LARP_GAME_EXE=%LARP_GAME_DIR%\game_scarlett_master.exe"
if not exist "%LARP_GAME_EXE%" (
    echo ERROR: game_scarlett_master.exe not found at %LARP_GAME_EXE%
    echo Re-run 1-Select-Game-Folder.bat and pick the right folder.
    pause
    exit /b 1
)

for %%d in (cache data logs) do if not exist "%LARP_ROOT%\%%d" mkdir "%LARP_ROOT%\%%d"
rem First start: seed the tested settings; F10 changes are kept afterwards.
if not exist "%LARP_ROOT%\data\7952987A\settings.ini" (
    mkdir "%LARP_ROOT%\data\7952987A" 2>nul
    copy /y "%LARP_ROOT%\recommended-settings.ini" "%LARP_ROOT%\data\7952987A\settings.ini" >nul
)

set "LARP_CACHE_DIR=%LARP_ROOT%\cache"
set "LARP_DATA_DIR=%LARP_ROOT%\data"
set "LARP_SHADER_REPLACE=%LARP_ROOT%\bin\shader-replace"
set "LARP_FSR_PATH=%LARP_ROOT%\bin\fsr"
set "LARP_XESS_PATH=%LARP_ROOT%\bin\xess"
set "LARP_XESS_FG=2"
set "LARP_VIEW_HEAP=uncapped"
set "LARP_SKIP_INTRO=1"
set "LARP_PRESENT_WAIT=0"
if /i "%~2"=="dred" set "LARP_D3D12_DRED=1"

echo Starting larp amd-mix (%CONSOLE%)  F10 = settings
pushd "%LARP_ROOT%"
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$log = Join-Path $env:LARP_ROOT ('logs\larp-{0:yyyyMMdd-HHmmss}.log' -f (Get-Date)); Write-Host ('Log: ' + $log); & (Join-Path $env:LARP_ROOT 'bin\larp.exe') run $env:LARP_GAME_EXE --console $env:CONSOLE --execute 2>&1 | Tee-Object -LiteralPath $log; exit $LASTEXITCODE"
set "RC=%ERRORLEVEL%"
popd
if not "%RC%"=="0" (
    echo.
    echo larp ended with code %RC%. Bundling the logs:
    "%LARP_ROOT%\bin\larp.exe" zip-logs
    echo Review the zip for personal information before sharing it.
    pause
)
exit /b %RC%
