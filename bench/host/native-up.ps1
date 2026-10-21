# Start one native `ollama serve` per GPU (ports 11435, 11436) and optionally an
# nginx least_conn proxy in Docker. Run ON the Ollama host (pwsh -NoProfile -File).
#
#   pwsh -NoProfile -File native-up.ps1 -Parallel0 4 -Parallel1 1 -ProxyPort 11437
#
# Processes are created through WMI so they survive the SSH session that
# started them (Windows OpenSSH kills its session's process tree on logout).
# Stop everything with native-down.ps1.
param(
    [int]$Parallel0 = 4,          # OLLAMA_NUM_PARALLEL on GPU 0
    [int]$Parallel1 = 1,          # OLLAMA_NUM_PARALLEL on GPU 1
    [int]$ProxyPort = 0,          # 0 = no proxy
    [string]$NginxConf = "$PSScriptRoot\nginx-weighted.conf",
    [string]$KvCache = "q8_0"
)
$exe = (Get-Command ollama).Source
$models = [Environment]::GetEnvironmentVariable("OLLAMA_MODELS", "Machine")
if (-not $models) { $models = [Environment]::GetEnvironmentVariable("OLLAMA_MODELS", "User") }
$logs = $env:TEMP
foreach ($gpu in 0, 1) {
    $port = 11435 + $gpu
    $parallel = @($Parallel0, $Parallel1)[$gpu]
    $envs = @(
        "CUDA_VISIBLE_DEVICES=$gpu", "OLLAMA_HOST=0.0.0.0:$port", "OLLAMA_NUM_PARALLEL=$parallel",
        "OLLAMA_FLASH_ATTENTION=1", "OLLAMA_KV_CACHE_TYPE=$KvCache", "OLLAMA_KEEP_ALIVE=-1",
        "LLAMA_ARG_CACHE_RAM=0"   # Ollama 0.35's llama-server otherwise keeps up to 8 GiB of prompt cache in RAM per model
    )
    if ($models) { $envs += "OLLAMA_MODELS=$models" }
    $sets = ($envs | ForEach-Object { "set $_&&" }) -join " "
    $cmd = "cmd.exe /c $sets `"$exe`" serve > `"$logs\ollama-$port.log`" 2>&1"
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $logs }
    "gpu $gpu port $port parallel $parallel -> pid $($r.ProcessId) (log $logs\ollama-$port.log)"
}
if ($ProxyPort -gt 0) {
    docker rm -f j2s-nginx 2>&1 | Out-Null
    docker run -d --name j2s-nginx -p "${ProxyPort}:80" --add-host host.docker.internal:host-gateway `
        -v "${NginxConf}:/etc/nginx/nginx.conf:ro" nginx:latest | Out-Null
    "proxy on $ProxyPort -> $NginxConf"
}
Start-Sleep -Seconds 5
Get-NetTCPConnection -State Listen | Where-Object LocalPort -in 11435, 11436, $ProxyPort |
    ForEach-Object { "listening $($_.LocalPort) ($((Get-Process -Id $_.OwningProcess).ProcessName))" }
