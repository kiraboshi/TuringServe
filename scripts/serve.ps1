[CmdletBinding()]
param(
    [string]$Model = $env:TURINGSERVE_MODEL,
    [ValidateRange(1,65535)][int]$Port = 1235,
    [ValidateRange(128,262144)][int]$Context = 4096,
    [ValidateRange(0,999)][int]$GpuLayers = 999,
    [ValidateSet('on','off','auto')][string]$Reasoning = 'off',
    [string]$Alias
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$bin = Join-Path $root 'build\bin'
$exe = Join-Path $bin 'turing-serve.exe'
if (!(Test-Path -LiteralPath $exe)) { throw 'Run scripts\build.ps1 first.' }
if (!$Model -and (Test-Path "$root\model.local.txt")) {
    $Model = (Get-Content -LiteralPath "$root\model.local.txt" -Raw).Trim()
}
if (!$Model -or !(Test-Path -LiteralPath $Model -PathType Leaf)) {
    throw 'Pass -Model with a local GGUF path, or set TURINGSERVE_MODEL.'
}
$Model = (Resolve-Path -LiteralPath $Model).Path
if (!$Alias) { $Alias = [IO.Path]::GetFileNameWithoutExtension($Model) }
$env:Path = "$bin;$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin;$env:Path"
& $exe -m $Model --host 127.0.0.1 --port $Port --alias $Alias -c $Context -ngl $GpuLayers -fa on --jinja --reasoning $Reasoning --metrics
if ($LASTEXITCODE) { throw "TuringServe exited with code $LASTEXITCODE." }
