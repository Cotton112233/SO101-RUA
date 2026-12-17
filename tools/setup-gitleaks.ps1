# Windows x64. Installs into this repository only.
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $common = git rev-parse --git-common-dir
    if ($LASTEXITCODE) { throw 'Open this project as a Git repository first.' }
    $hooks = git config --get core.hooksPath
    if ($hooks -and $hooks -ne '.githooks') { throw "Existing hooks directory: $hooks" }
    $bin = Join-Path $common 'tools/gitleaks'
    [void](New-Item -ItemType Directory -Path $bin -Force)
    $zip = Join-Path $bin 'gitleaks_8.30.1_windows_x64.zip'
    $sha = 'd29144deff3a68aa93ced33dddf84b7fdc26070add4aa0f4513094c8332afc4e'
    if (!(Test-Path -LiteralPath $zip)) {
        Invoke-WebRequest 'https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_windows_x64.zip' -OutFile $zip
    }
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $sha) { throw 'Checksum mismatch' }
    Expand-Archive -LiteralPath $zip -DestinationPath $bin -Force
    & (Join-Path $bin 'gitleaks.exe') version
    if ($LASTEXITCODE) { throw 'Gitleaks unavailable' }
    git config --local core.hooksPath .githooks
    if ($LASTEXITCODE) { throw 'Could not enable hooks' }
} finally {
    Pop-Location
}
