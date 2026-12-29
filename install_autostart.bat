@echo off
setlocal
set "STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
copy /Y "%~dp0start_bot.vbs" "%STARTUP%\local_ai_tg_bot.vbs" >nul
if errorlevel 1 (
  echo Could not copy the launcher. Check your user permissions.
  pause
  exit /b 1
)
echo Installed. The bot starts quietly at every Windows login.
echo Logs: %~dp0bot.log
echo To remove it, run uninstall_autostart.bat
pause
