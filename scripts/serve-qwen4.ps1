[CmdletBinding()]
param(
    [ValidateRange(1,65535)][int]$Port = 1235,
    [ValidateRange(1,40)][int]$CpuExpertLayers,
    [ValidateRange(512,16384)][int]$Context = 2048,
    [ValidateRange(1,64)][int]$Threads = [Math]::Min([Environment]::ProcessorCount, 12),
    [string]$Quant,
    [switch]$Mtp,
    [switch]$LongPrefill,
    [switch]$NoUi,
    [ValidatePattern('^(0|auto|stream|[1-9][0-9]*)$')][string]$ExpertCacheMB = '0',
    [ValidateRange(2,128)][int]$NumLayers = 40,
    [string]$BuildDir
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (!$BuildDir) {
    $BuildDir = if ($IsLinux) { Join-Path $root 'build-cuda' } else { Join-Path $root 'build' }
}
$bin = Join-Path ([IO.Path]::GetFullPath($BuildDir)) 'bin'
$models = Join-Path $root 'models'
$binary = if ($IsLinux) { 'turing-serve' } else { 'turing-serve.exe' }
$exe = Join-Path $bin $binary
if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Missing $exe" }

$candidates = if ($Quant) {
    @("Qwen4-35B-A3B-$Quant", $Quant)
} else {
    @('Qwen4-35B-A3B-UD-Q2_K_XL', 'Qwen4-35B-A3B-UD-Q4_K_M')
}
$stem = $null
foreach ($c in $candidates) {
    $p1 = Join-Path $models "$c\$c-00001-of-00002.gguf"
    $p2 = Join-Path $models "$c\$c-00002-of-00002.gguf"
    if ((Test-Path -LiteralPath $p1 -PathType Leaf) -and (Test-Path -LiteralPath $p2 -PathType Leaf)) {
        $stem = $c
        break
    }
}
if (!$stem) {
    throw "No Qwen4-35B-A3B two-shard GGUF found under $models (checked: $($candidates -join ', '))."
}
$model = Join-Path $models "$stem\$stem-00001-of-00002.gguf"
$isQ2 = $stem -match 'Q2|IQ2'

function Get-FreeVramMiB {
    try {
        $raw = & nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null
        if ($raw) {
            $first = ($raw | Select-Object -First 1).ToString().Trim()
            [int]$mib = 0
            if ([int]::TryParse($first, [ref]$mib)) { return $mib }
        }
    } catch {}
    Write-Warning 'Could not detect free VRAM via nvidia-smi; using fallback GPU expert block counts.'
    return 0
}

function Build-CpuBlockRegex([int]$firstCpuBlock) {
    # Matches blk.<k>.ffn_(up|down|gate|gate_up)_exps.weight for k in [$firstCpuBlock..($NumLayers-1)].
    $lastCpuBlock = $NumLayers - 1
    $pattern = 'token_embd\.weight=CPU'
    if ($firstCpuBlock -le $lastCpuBlock) {
        $nums = ($firstCpuBlock..$lastCpuBlock) -join '|'
        $pattern += ",^blk\.($nums)\.ffn_(up|down|gate|gate_up)_exps\.weight$=CPU"
    }
    return $pattern
}

$previous = $env:Path
$prevRs = $env:LLAMA_QWEN4_RS
$prevCache = $env:TURINGSERVE_EXPERT_CACHE_MB
try {
    if (!$IsLinux) { $env:Path = "$bin;$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin;$previous" }
    $batch = if ($Mtp) { 256 } else { 512 }
    $options = @(
        '-m', $model, '--host', '127.0.0.1', '--port', $Port, '--alias', 'Qwen4-35B-A3B'
        '-c', $Context, '-np', 1, '-t', $Threads, '-tb', $Threads, '-b', $batch, '-ub', $batch
        '-ngl', 999, '--mmap', '--no-repack'
        '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0'
        '--jinja', '--reasoning', 'off', '--metrics', '--no-warmup', '--cache-ram', 0
        '--ctx-checkpoints', 1
    )
    $webui = Join-Path $root 'webui'
    if ($NoUi) {
        $options += '--no-ui'
    } elseif (Test-Path -LiteralPath (Join-Path $webui 'index.html') -PathType Leaf) {
        $options += @('--path', $webui)
    }

    if ($ExpertCacheMB -eq '0') {
        Write-Host 'TuringServe expert cache: default profile (TURINGSERVE_EXPERT_CACHE_MB unset)'
        Remove-Item Env:TURINGSERVE_EXPERT_CACHE_MB -ErrorAction SilentlyContinue
        # For UD-Q2_K_XL (IQ3_XXS/IQ3_S experts), pinned PCIe op-offload is ~5x faster on prefill.
        # For UD-Q4_K_M, CPU AVX2 is faster on short prompts unless -LongPrefill is passed.
        if (!$isQ2 -and !$LongPrefill) {
            $options += '--no-op-offload'
        }
        if ($PSBoundParameters.ContainsKey('CpuExpertLayers')) {
            $options += @('-ot', 'token_embd\.weight=CPU', '-ncmoe', $CpuExpertLayers)
        } else {
            $freeVram = Get-FreeVramMiB
            $ctxExtra = [Math]::Max(0, [int](($Context - 2048) * 0.06))
            if ($isQ2) {
                # Base GPU footprint: trunk (1611) + output (398) + q8 KV (120) + compute/staging (~740) + WDDM safety (650)
                $baseMiB = if ($Mtp) { 3650 + $ctxExtra } else { 3520 + $ctxExtra }
                $gpuBlocks = if ($freeVram -gt 0) {
                    [Math]::Max(4, [Math]::Min(13, [int][Math]::Floor(($freeVram - $baseMiB) / 306)))
                } else {
                    if ($Mtp) { 10 } else { 12 }
                }
                if ($Mtp) { $gpuBlocks = [Math]::Min($gpuBlocks, 10) }
                Write-Host "TuringServe Q2 auto-budget: free VRAM=$freeVram MiB -> pinning $gpuBlocks GPU expert blocks (blk.0..$($gpuBlocks-1))"
                $options += @('-ot', (Build-CpuBlockRegex $gpuBlocks))
            } else {
                $baseMiB = if ($Mtp) { 4220 + $ctxExtra } elseif ($LongPrefill) { 3820 + $ctxExtra } else { 3420 + $ctxExtra }
                $gpuBlocks = if ($freeVram -gt 0) {
                    [Math]::Max(2, [Math]::Min(8, [int][Math]::Floor(($freeVram - $baseMiB) / 448)))
                } else {
                    if ($Mtp) { 6 } elseif ($LongPrefill) { 7 } else { 8 }
                }
                if ($Mtp) { $gpuBlocks = [Math]::Min($gpuBlocks, 6) }
                Write-Host "TuringServe Q4 auto-budget: free VRAM=$freeVram MiB -> pinning $gpuBlocks GPU expert blocks (blk.0..$($gpuBlocks-1))"
                $options += @('-ot', (Build-CpuBlockRegex $gpuBlocks))
            }
        }
    } else {
        $expertCacheValue = $ExpertCacheMB.ToLowerInvariant()
        $env:TURINGSERVE_EXPERT_CACHE_MB = $expertCacheValue
        $cacheMode = switch ($expertCacheValue) {
            'auto' { 'auto budget from free VRAM' }
            'stream' { 'stream-only (no LRU cache allocation)' }
            default { "explicit budget of $expertCacheValue MB" }
        }
        Write-Host "TuringServe expert cache: $cacheMode (TURINGSERVE_EXPERT_CACHE_MB=$expertCacheValue)"
        $options += @('-ot', 'token_embd\.weight=CPU,^blk\.[0-9]+\.ffn_(up|down|gate|gate_up)_exps\.weight$=CPU')
    }
    if ($Mtp) {
        $env:LLAMA_QWEN4_RS = '4'
        $options += @(
            '--spec-type', 'draft-mtp'
            '--spec-draft-n-max', 4, '--spec-draft-n-min', 1, '--spec-draft-p-min', '0.55'
            '-ctkd', 'q8_0', '-ctvd', 'q8_0'
        )
    } else {
        Remove-Item Env:LLAMA_QWEN4_RS -ErrorAction SilentlyContinue
    }
    & $exe @options
    if ($LASTEXITCODE) { throw "TuringServe exited with code $LASTEXITCODE." }
} finally {
    if (!$IsLinux) { $env:Path = $previous }
    if ($null -eq $prevRs) { Remove-Item Env:LLAMA_QWEN4_RS -ErrorAction SilentlyContinue } else { $env:LLAMA_QWEN4_RS = $prevRs }
    if ($null -eq $prevCache) { Remove-Item Env:TURINGSERVE_EXPERT_CACHE_MB -ErrorAction SilentlyContinue } else { $env:TURINGSERVE_EXPERT_CACHE_MB = $prevCache }
}
