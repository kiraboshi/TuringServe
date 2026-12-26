[CmdletBinding()]
param([ValidateRange(1, 64)][int]$Jobs = 6)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Install the Visual Studio x64 C++ build tools.' }
$vcvars = "$vs\VC\Auxiliary\Build\vcvars64.bat"
$cmakeRoot = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake"
$cudaRoot = "$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA\v12.4"
if (!(Test-Path "$cudaRoot\bin\nvcc.exe")) { $cudaRoot = $env:CUDA_PATH }
if (!(Test-Path "$cudaRoot\bin\nvcc.exe")) { throw 'Install the CUDA Toolkit with sm_75 support.' }
# Import the developer environment only inside this build process.
$vars = & $env:ComSpec /d /s /c "`"$vcvars`" >nul && set"
if ($LASTEXITCODE) { throw 'MSVC environment setup failed.' }
foreach ($line in $vars) {
    if ($line -match '^([^=]+)=(.*)$') {
        [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
    }
}
$env:Path = "$cudaRoot\bin;$cmakeRoot\CMake\bin;$cmakeRoot\Ninja;$env:Path"
$build = Join-Path $root 'build'
& cmake -S $root -B $build -G Ninja -U CMAKE_PROJECT_INCLUDE -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_NCCL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON
if ($LASTEXITCODE) { throw 'CMake configuration failed.' }
& cmake --build $build --target turing-serve llama-bench llama-completion test-backend-ops -j $Jobs
if ($LASTEXITCODE) { throw 'Compilation failed.' }
