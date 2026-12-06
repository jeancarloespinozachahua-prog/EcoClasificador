@echo off
rem Doble clic o:  ejecutar.bat  [todo | fotos | web]
cd /d "%~dp0"
where py >nul 2>nul && (py -3 ejecutar_todo.py %* & goto fin)
where python >nul 2>nul && (python ejecutar_todo.py %* & goto fin)
echo No se encontro Python. Instala Python 3.12 desde https://www.python.org/downloads/ marcando "Add python.exe to PATH".
:fin
pause
