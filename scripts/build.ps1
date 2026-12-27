[CmdletBinding()]
param(
    [ValidateRange(1, 64)][int]$Jobs = 6,
    [ValidatePattern('^[0-9]{2,3}(\.[0-9]+)?$')][string]$CudaArch = '75',
    [string]$BuildDir,
    [switch]$Test
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Install the Visual Studio x64 C++ build tools.' }
$vs = $vs.Trim()
$vcvars = "$vs\VC\Auxiliary\Build\vcvars64.bat"
$cmakeRoot = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake"
$cudaRoot = "$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA\v12.4"
if (!(Test-Path "$cudaRoot\bin\nvcc.exe")) { $cudaRoot = $env:CUDA_PATH }
if (!(Test-Path "$cudaRoot\bin\nvcc.exe")) { throw 'Install the CUDA Toolkit with sm_75 support.' }

$build = if ($BuildDir) { [IO.Path]::GetFullPath($BuildDir) } else { Join-Path $root 'build' }
$cacheFile = Join-Path $build 'CMakeCache.txt'
if (Test-Path -LiteralPath $cacheFile -PathType Leaf) {
    $compilerLine = Get-Content -LiteralPath $cacheFile | Where-Object { $_ -match '^CMAKE_CXX_COMPILER:[A-Z]+=(.+)$' } | Select-Object -First 1
    if ($compilerLine -and $compilerLine -match '^CMAKE_CXX_COMPILER:[A-Z]+=(.+)$') {
        $cachedCompiler = $Matches[1].Trim().Replace('/', '\')
        $vsPrefix = $vs.TrimEnd('\').Replace('/', '\') + '\'
        if (!$cachedCompiler.StartsWith($vsPrefix, [StringComparison]::OrdinalIgnoreCase)) {
            Write-Warning "CMake cache compiler '$cachedCompiler' does not belong to selected Visual Studio '$vs'. Clear $build or CMakeCache.txt if configuration fails."
        }
    }
}

# Import the developer environment only inside this build process.
$vars = & $env:ComSpec /d /s /c "`"$vcvars`" && set"
if ($LASTEXITCODE) { throw "MSVC environment setup failed (vcvars64.bat exited with code $LASTEXITCODE)." }
foreach ($line in $vars) {
    $cleanLine = "$line".TrimEnd("`r")
    if ($cleanLine -match '^([^=]+)=(.*)$') {
        [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
    }
}
$includeDirs = @($env:INCLUDE -split ';' | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Container) })
if (!$env:INCLUDE -or $includeDirs.Count -eq 0) {
    throw "MSVC environment import did not produce a valid INCLUDE path (INCLUDE='$env:INCLUDE'). Check $vcvars."
}
$env:Path = "$cudaRoot\bin;$cmakeRoot\CMake\bin;$cmakeRoot\Ninja;$env:Path"

& cmake -S $root -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$CudaArch" -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_NCCL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON
if ($LASTEXITCODE) { throw 'CMake configuration failed.' }
& cmake --build $build --target turing-serve llama-bench llama-completion test-backend-ops test-neuron-lab test-server-lab test-q4-routing -j $Jobs
if ($LASTEXITCODE) { throw 'Compilation failed.' }

if ($Test) {
    $env:Path = "$build\bin;$cudaRoot\bin;$env:Path"
    & ctest --test-dir $build --output-on-failure -LE cuda
    if ($LASTEXITCODE) { throw 'ctest failed.' }

    $pyExe = $null
    $pyArgs = @()
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        & $pyLauncher.Source -3 -c "import sys" 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { $pyExe = $pyLauncher.Source; $pyArgs = @('-3') }
    }
    if (!$pyExe) {
        $pyCmd = Get-Command python -ErrorAction SilentlyContinue
        if ($pyCmd) {
            & $pyCmd.Source -c "import sys" 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) { $pyExe = $pyCmd.Source }
        }
    }
    if (!$pyExe) { throw 'Python 3 was not found (tried py -3 and python); install Python 3 to run unit tests.' }

    & $pyExe @pyArgs -m unittest discover -s "$root\tools\neuron_lab" -v
    if ($LASTEXITCODE) { throw 'Python unit tests failed.' }
}
