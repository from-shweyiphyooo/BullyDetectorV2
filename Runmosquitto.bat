@echo off
cd /d "%~dp0"
mosquitto -c ".\mosquitto_ite.conf" -v
pause