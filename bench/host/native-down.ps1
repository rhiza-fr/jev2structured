# Stop the per-GPU `ollama serve` processes started by native-up.ps1 and the proxy.
# Leaves the Ollama tray app (its own server on 11434) alone.
Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object LocalPort -in 11435, 11436 |
    ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -Confirm:$false; "stopped pid $($_.OwningProcess) on $($_.LocalPort)" }
docker rm -f j2s-nginx 2>&1 | Out-Null
