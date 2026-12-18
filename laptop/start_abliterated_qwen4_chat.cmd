@echo off
rem Clean abliterated Qwen 4 chat (made by huihui): no tools, no hidden text, only what you type.
rem Double-click this file. The chat page opens by itself when the model is ready.
rem Keep this window open while you chat; close it to stop the model and free the RAM.
title Abliterated Qwen 4 chat (close this window to stop)
cd /d "%~dp0"

rem Wait in the background until the model has loaded, then open the chat page
start "" /b powershell -NoProfile -Command "for ($i = 0; $i -lt 120; $i++) { try { $null = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:8080/health; Start-Process http://127.0.0.1:8080; break } catch { Start-Sleep 1 } }"

rem The small batches, --no-repack and --cache-ram 0 keep the model from filling the RAM.
rem The template file makes the model ignore the chat page's built-in tools.
llama_cpp\bin\llama-server.exe -m models\qwen4_huihui\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -c 4096 -np 1 -b 32 -ub 32 --no-repack --cache-ram 0 --reasoning off --chat-template-file qwen4_chat_no_tools.jinja --alias "Qwen 4 (abliterated)" --host 127.0.0.1 --port 8080
pause
