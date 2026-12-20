[CmdletBinding()]
param([ValidateRange(0,32)][int]$Workers=0,[ValidateRange(1,12)][int]$Downloads=4,[switch]$KeepRaw)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not [Environment]::Is64BitOperatingSystem) { throw '64-bit Windows required.' }
if ($PSScriptRoot.Length -gt 130) { throw 'Extract to a shorter local path, for example C:\EEG.' }
if (-not (Get-Command curl.exe -ErrorAction SilentlyContinue)) { throw 'Windows curl.exe is missing.' }
New-Item -Path work -ItemType Directory -Force | Out-Null
try {
    $guard = [IO.File]::Open((Join-Path $PSScriptRoot 'work\run.lock'),'OpenOrCreate','ReadWrite','None')
} catch { throw 'Another instance is active or the folder is not writable.' }
try {
    $env:PYTHONNOUSERSITE='1'
    $env:PYTHONUTF8='1'
    $env:PYTHONPATH=''
    $env:PYTHONHOME=''
    $env:PIP_DISABLE_PIP_VERSION_CHECK='1'
    $venv = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    $private = Join-Path $PSScriptRoot 'runtime\python.exe'
    function Test-EEGPython([string]$exe) {
        if (-not $exe -or -not (Test-Path -LiteralPath $exe)) {return $false}
        & $exe -c "import sys,struct;sys.exit(0 if sys.version_info[:2] in [(3,11),(3,12)] and struct.calcsize('P')==8 else 1)" 2>$null
        return ($LASTEXITCODE -eq 0)
    }
    if (-not (Test-EEGPython $venv)) {
        $base = $null
        $options = @($private)
        foreach ($version in '312','311') {
            $options += "$env:LOCALAPPDATA\Programs\Python\Python$version\python.exe"
            $options += "$env:ProgramFiles\Python$version\python.exe"
        }
        $options += @(Get-Command python.exe -All -ErrorAction SilentlyContinue | Where-Object { $_.Source -notmatch 'WindowsApps' } | ForEach-Object { $_.Source })
        foreach ($candidate in $options) {
            if (Test-EEGPython $candidate) { $base=$candidate; break }
        }
        if (-not $base) {
            Write-Host 'Setting up local Python 3.12.10 from python.org ...'
            $installer=Join-Path $PSScriptRoot 'work\python-3.12.10-amd64.exe'
            & curl.exe -fSL --retry 4 -o $installer 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe'
            if ($LASTEXITCODE -ne 0) { throw 'Python download failed. Re-run this command.' }
            $sig=Get-AuthenticodeSignature -FilePath $installer
            if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'Python Software Foundation') { throw 'Python installer signature check failed.' }
            $arguments='/quiet InstallAllUsers=0 Include_launcher=0 Include_test=0 Include_doc=0 Include_tcltk=0 Include_pip=1 Shortcuts=0 AssociateFiles=0 PrependPath=0 TargetDir="' + $PSScriptRoot + '\runtime"'
            $proc=Start-Process -FilePath $installer -ArgumentList $arguments -Wait -PassThru
            if (-not (Test-EEGPython $private)) {throw "Python setup failed ($($proc.ExitCode)). Install Python 3.12 x64 for this user and rerun."}
            $base=$private
        }
        & $base -m venv --clear .venv
        if ($LASTEXITCODE -ne 0) {throw 'Unable to create the local virtual environment.'}
        Remove-Item work\deps.ok -Force -ErrorAction SilentlyContinue
    }
    $hash=(Get-FileHash requirements.txt -Algorithm SHA256).Hash
    if ((-not (Test-Path work\deps.ok)) -or ((Get-Content work\deps.ok -Raw).Trim() -ne $hash)) {
        & $venv -m pip install '--only-binary=:all:' --retries 6 --timeout 90 -r requirements.txt
        if ($LASTEXITCODE -ne 0) {throw 'Package setup interrupted. Run the same command again.'}
        & $venv -c "import lightgbm,psutil,scipy,pandas,sklearn,matplotlib"
        if ($LASTEXITCODE -ne 0) {throw 'Import check failed. Check Microsoft Visual C++ x64 runtime.'}
        Set-Content work\deps.ok $hash
    }
    $jobArgs=@('-u','main.py','--workers',"$Workers",'--downloads',"$Downloads")
    if ($KeepRaw) {$jobArgs+='--keep'}
    & $venv @jobArgs
    if ($LASTEXITCODE -ne 0) {throw 'Run stopped. Completed checkpoints are retained. See work\progress.log and rerun the same command.'}
} finally { $guard.Dispose() }
