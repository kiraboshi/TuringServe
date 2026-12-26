[CmdletBinding()]
param(
    [ValidateRange(1,65535)][int]$Port = 1235,
    [ValidateRange(1,40)][int]$CpuExpertLayers,
    [ValidateRange(512,16384)][int]$Context = 2048
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$bin = Join-Path $root 'build\bin'
$models = Join-Path $root 'models'
$exe = Join-Path $bin 'turing-serve.exe'
$stem = 'Qwen4-35B-A3B-UD-Q4_K_M'
$model = Join-Path $models "$stem\$stem-00001-of-00002.gguf"
$part2 = Join-Path $models "$stem\$stem-00002-of-00002.gguf"
foreach ($path in $exe,$model,$part2) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing $path" }
}
$previous = $env:Path
try {
    $env:Path = "$bin;$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin;$previous"
    $options = @(
        '-m', $model, '--host', '127.0.0.1', '--port', $Port, '--alias', 'Qwen4-35B-A3B'
        '-c', $Context, '-np', 1, '-t', 6, '-tb', 6, '-b', 256, '-ub', 256
        '-ngl', 999, '--mmap', '--no-repack'
        '-fa', 'on', '--jinja', '--reasoning', 'off', '--metrics', '--no-warmup', '--cache-ram', 0
        '--ctx-checkpoints', 1
    )
    if ($PSBoundParameters.ContainsKey('CpuExpertLayers')) {
        $options += @('-ncmoe', $CpuExpertLayers)
    } else {
        # This quant uses smaller expert matrices in blocks 0..7. Keep those
        # on CUDA, along with attention, routers and the shared experts.
        $options += @('-ot', '^blk\.([89]|[1-3][0-9])\.ffn_(up|down|gate|gate_up)_exps\.weight$=CPU')
    }
    & $exe @options
    if ($LASTEXITCODE) { throw "TuringServe exited with code $LASTEXITCODE." }
} finally {
    $env:Path = $previous
}
