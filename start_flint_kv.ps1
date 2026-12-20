$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0,1"
$env:PATH = "C:\Users\andre\.unsloth\studio\unsloth_studio\Lib\site-packages\torch\lib;C:\Users\andre\.unsloth\llama.cpp\build\bin\Release;$env:PATH"
Set-Location "C:\Users\andre\.unsloth\llama.cpp\build\bin\Release"

$slotDir = "c:\Users\andre\Documents\antigravity\fearless-bell\kv-rag\cartridges"
New-Item -ItemType Directory -Force -Path $slotDir | Out-Null

.\llama-server.exe `
  -m "F:\models\flint-v1.1\flint-v1.1-UD-IQ3_XXS.gguf" `
  --host 127.0.0.1 --port 8082 `
  -c 131072 -np 1 -t 8 -tb 8 -ngl 99 `
  -cmoe --no-repack `
  -sm layer -ts 0.65,0.35 `
  --poll 100 --prio 2 `
  --cache-reuse 256 `
  --slot-save-path "$slotDir" `
  --load-mode mmap --jinja `
  -fa on -ctk q4_0 -ctv q4_0 `
  --batch-size 2048 --ubatch-size 1024 `
  --spec-type none `
  --temp 0.6 --top-p 0.9 --top-k 40 --min-p 0.05
