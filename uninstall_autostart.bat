@echo off
setlocal
set "STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
del /Q "%STARTUP%\local_ai_tg_bot.vbs"
echo Removed from autostart. The bot files are unchanged.
pause
