@echo off
rem Build the mod and launch the Minecraft client (ForgeGradle runClient).
rem Usage: build_and_launch.bat [build-only|launch-only]
setlocal
cd /d "%~dp0"

rem Pick a JDK 17 if JAVA_HOME is not already set to one.
if not defined JAVA_HOME (
    if exist "C:\code\jdk17\bin\java.exe" set "JAVA_HOME=C:\code\jdk17"
    if not defined JAVA_HOME if exist "E:\application\JDK\bin\java.exe" set "JAVA_HOME=E:\application\JDK"
)
if defined JAVA_HOME echo JAVA_HOME=%JAVA_HOME%

if /i "%~1"=="launch-only" goto launch

echo === Building ===
call gradlew.bat build
if errorlevel 1 (
    echo BUILD FAILED
    pause
    exit /b 1
)
echo === Build OK ===
if /i "%~1"=="build-only" exit /b 0

:launch
echo === Launching client ===
call gradlew.bat runClient
if errorlevel 1 (
    echo CLIENT EXITED WITH ERROR
    pause
    exit /b 1
)
endlocal
