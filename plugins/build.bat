@echo off
rem Rebuild both plugins (32-bit, Visual Studio Build Tools). Set VCVARS to your own vcvars32.bat.
if not defined VCVARS set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars32.bat"
call "%VCVARS%" >nul
cd /d "%~dp0camera"
cl /nologo /LD /O2 /EHsc /W3 gtasa_camera.cpp /Fe:gtasa_camera.asi /link d3d9.lib user32.lib
cd /d "%~dp0performance"
cl /nologo /LD /O2 /EHsc /W3 projai_perf.cpp /Fe:projai_perf.asi /link user32.lib dwmapi.lib
