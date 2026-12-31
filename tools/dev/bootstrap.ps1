param(
    [ValidateSet('setup', 'run', 'tools')]
    [string]$Action = 'setup',
    [switch]$Fake,
    [switch]$Robot
)

# Keep PATH changes inside this process; never edit a user's shell profile.
$script:BootstrapRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent

function Get-BootstrapPlatform {
    if ($env:OS -ne 'Windows_NT') { throw 'Use bootstrap.sh on macOS.' }
    $architecture = $env:PROCESSOR_ARCHITECTURE
    if ($env:PROCESSOR_ARCHITEW6432) { $architecture = $env:PROCESSOR_ARCHITEW6432 }
    switch ($architecture) {
        'AMD64' { return @{ Node = 'x64'; Uv = 'x86_64-pc-windows-msvc' } }
        'ARM64' { return @{ Node = 'arm64'; Uv = 'aarch64-pc-windows-msvc' } }
        default { throw "Unsupported Windows architecture: $architecture" }
    }
}

function Get-BootstrapVersion {
    param([string]$Executable, [string[]]$Arguments = @('--version'))
    try {
        $output = & $Executable @Arguments 2>$null
        if ($LASTEXITCODE -eq 0) { return ($output -join "`n").Trim() }
    } catch { }
    return ''
}

function Invoke-BootstrapCommand {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code ${LASTEXITCODE}: $Executable" }
}

function Get-BootstrapDownload {
    param([string]$Url, [string]$Destination)
    Write-Host "Downloading $Url"
    Invoke-WebRequest -Uri $Url -OutFile $Destination -UseBasicParsing -ErrorAction Stop
}

function Test-BootstrapChecksum {
    param([string]$Archive, [string]$Manifest, [string]$FileName)
    $checksums = @(Get-Content -LiteralPath $Manifest | ForEach-Object {
        $parts = $_.Trim() -split '\s+', 2
        if ($parts.Length -eq 2 -and $parts[1].TrimStart('*') -ceq $FileName) { $parts[0] }
    })
    if ($checksums.Count -ne 1 -or $checksums[0] -notmatch '^[0-9a-fA-F]{64}$') {
        throw "No unique SHA-256 checksum for $FileName."
    }
    $actual = (Get-FileHash -LiteralPath $Archive -Algorithm SHA256).Hash
    if ($actual -ine $checksums[0]) { throw "Checksum mismatch for $FileName." }
}

function Install-BootstrapArchive {
    param([string]$Url, [string]$ManifestUrl, [string]$FileName,
          [string]$Directory, [string]$Destination)
    $stage = Join-Path $script:BootstrapTools ('.staging-' + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $stage -ErrorAction Stop | Out-Null
    try {
        $archive = Join-Path $stage 'archive.zip'
        $manifest = Join-Path $stage 'checksums.txt'
        Get-BootstrapDownload $Url $archive
        Get-BootstrapDownload $ManifestUrl $manifest
        Test-BootstrapChecksum $archive $manifest $FileName
        $expanded = Join-Path $stage 'expanded'
        Expand-Archive -LiteralPath $archive -DestinationPath $expanded -ErrorAction Stop
        $source = $expanded
        if ($Directory) { $source = Join-Path $expanded $Directory }
        if (-not (Test-Path -LiteralPath $source -PathType Container)) { throw 'Unexpected archive layout.' }
        if (Test-Path -LiteralPath $Destination) { throw "Tool directory already exists: $Destination" }
        Move-Item -LiteralPath $source -Destination $Destination -ErrorAction Stop
    } finally {
        Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Initialize-BootstrapNode {
    $candidate = Get-Command node -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($candidate -and (Get-BootstrapVersion $candidate.Source) -eq "v$script:BootstrapNodeVersion") {
        $npm = Get-Command npm.cmd -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($npm) {
            $cli = Join-Path (Split-Path $npm.Source -Parent) 'node_modules/npm/bin/npm-cli.js'
            if ((Test-Path -LiteralPath $cli) -and
                (Get-BootstrapVersion $candidate.Source @($cli, '--version')) -eq $script:BootstrapNpmVersion) {
                $script:BootstrapNode = $candidate.Source
                Write-Host "Reusing Node.js $script:BootstrapNodeVersion and npm $script:BootstrapNpmVersion."
                return
            }
        }
    }
    $directory = "node-v$script:BootstrapNodeVersion-win-$($script:BootstrapPlatform.Node)"
    $nodeHome = Join-Path $script:BootstrapTools $directory
    $filename = "$directory.zip"
    if (-not (Test-Path -LiteralPath $nodeHome -PathType Container)) {
        $baseUrl = "https://nodejs.org/dist/v$script:BootstrapNodeVersion"
        Install-BootstrapArchive "$baseUrl/$filename" "$baseUrl/SHASUMS256.txt" $filename $directory $nodeHome
    }
    $script:BootstrapNode = Join-Path $nodeHome 'node.exe'
    if ((Get-BootstrapVersion $script:BootstrapNode) -ne "v$script:BootstrapNodeVersion") {
        throw "Invalid cached Node.js: $nodeHome"
    }
    $env:PATH = "$nodeHome;$env:PATH"
    $cli = Join-Path $nodeHome 'node_modules/npm/bin/npm-cli.js'
    if ((Get-BootstrapVersion $script:BootstrapNode @($cli, '--version')) -ne $script:BootstrapNpmVersion) {
        Write-Host "Installing npm $script:BootstrapNpmVersion in $nodeHome."
        Invoke-BootstrapCommand $script:BootstrapNode @($cli, 'install', '--global', '--prefix', $nodeHome,
            '--ignore-scripts', '--no-audit', '--no-fund', '--registry=https://registry.npmjs.org', "npm@$script:BootstrapNpmVersion")
    }
    if ((Get-BootstrapVersion $script:BootstrapNode @($cli, '--version')) -ne $script:BootstrapNpmVersion) {
        throw "Could not prepare npm $script:BootstrapNpmVersion."
    }
    Write-Host "Using project-local Node.js $script:BootstrapNodeVersion and npm $script:BootstrapNpmVersion."
}

function Initialize-BootstrapUv {
    $candidate = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    $pattern = '^uv ' + [regex]::Escape($script:BootstrapUvVersion) + '(\s|$)'
    if ($candidate -and (Get-BootstrapVersion $candidate.Source) -match $pattern) {
        $script:BootstrapUv = $candidate.Source
        Write-Host "Reusing uv $script:BootstrapUvVersion."
        return
    }
    $uvHome = Join-Path $script:BootstrapTools "uv-$script:BootstrapUvVersion-$($script:BootstrapPlatform.Uv)"
    $filename = "uv-$($script:BootstrapPlatform.Uv).zip"
    if (-not (Test-Path -LiteralPath $uvHome -PathType Container)) {
        $baseUrl = "https://github.com/astral-sh/uv/releases/download/$script:BootstrapUvVersion"
        Install-BootstrapArchive "$baseUrl/$filename" "$baseUrl/$filename.sha256" $filename '' $uvHome
    }
    $script:BootstrapUv = Join-Path $uvHome 'uv.exe'
    if ((Get-BootstrapVersion $script:BootstrapUv) -notmatch $pattern) { throw "Invalid cached uv: $uvHome" }
    $env:PATH = "$uvHome;$env:PATH"
    Write-Host "Using project-local uv $script:BootstrapUvVersion."
}

function Invoke-Bootstrap {
    param([string]$Command, [bool]$UseFake, [bool]$UseRobot = $false)
    if ($UseFake -and $Command -ne 'run') { throw 'Only run accepts -Fake.' }
    if ($UseRobot -and ($UseFake -or $Command -eq 'tools')) { throw 'Only setup and run accept -Robot, without -Fake.' }
    $script:BootstrapPlatform = Get-BootstrapPlatform
    if ($UseRobot -and $script:BootstrapPlatform.Node -ne 'x64') {
        throw 'The robot environment needs x64 Windows: torch and other LeRobot dependencies have no ARM64 Windows packages.'
    }
    $script:BootstrapTools = Join-Path $script:BootstrapRoot '.dev-tools'
    $script:BootstrapNodeVersion = (Get-Content -LiteralPath (Join-Path $script:BootstrapRoot '.node-version') -Raw).Trim()
    $script:BootstrapUvVersion = (Get-Content -LiteralPath (Join-Path $script:BootstrapRoot '.uv-version') -Raw).Trim()
    $package = Get-Content -LiteralPath (Join-Path $script:BootstrapRoot 'lab/web/package.json') -Raw | ConvertFrom-Json
    $script:BootstrapNpmVersion = $package.engines.npm
    foreach ($version in @($script:BootstrapNodeVersion, $script:BootstrapUvVersion, $script:BootstrapNpmVersion)) {
        if ($version -notmatch '^\d+\.\d+\.\d+$') { throw "Invalid pinned version: $version" }
    }
    if ($package.engines.node -ne $script:BootstrapNodeVersion) { throw '.node-version and engines.node must match.' }
    New-Item -ItemType Directory -Path $script:BootstrapTools -Force | Out-Null
    $previousPath = $env:PATH
    $previousTls = [Net.ServicePointManager]::SecurityProtocol
    Push-Location $script:BootstrapRoot
    try {
        [Net.ServicePointManager]::SecurityProtocol = $previousTls -bor [Net.SecurityProtocolType]::Tls12
        Initialize-BootstrapNode
        Initialize-BootstrapUv
        if ($Command -eq 'tools') {
            Write-Host 'Tools are ready. Use this wrapper for setup/run; the parent terminal is unchanged.'
            return
        }
        $arguments = @('run', '--locked', '--extra', 'server', 'python', 'tools/dev/dev.py', $Command)
        if ($UseRobot) {
            # uv does not look for the root .python-version from a nested project.
            $python = (Get-Content -LiteralPath (Join-Path $script:BootstrapRoot '.python-version') -Raw).Trim()
            $arguments = @('run', '--locked', '--project', 'tools/robot', '--python', $python,
                'python', 'tools/dev/dev.py', $Command)
        }
        if ($UseFake) { $arguments += '--fake' }
        Invoke-BootstrapCommand $script:BootstrapUv $arguments
        if ($Command -eq 'setup' -and $UseRobot) {
            Write-Host 'Robot PC setup complete. Start with: powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\dev\bootstrap.ps1 run -Robot'
        } elseif ($Command -eq 'setup') {
            Write-Host 'Bootstrap setup complete. Start with: powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\dev\bootstrap.ps1 run'
            Write-Host 'For existing fake hardware mode, add -Fake.'
        }
    } finally {
        Pop-Location
        $env:PATH = $previousPath
        [Net.ServicePointManager]::SecurityProtocol = $previousTls
    }
}

if ($MyInvocation.InvocationName -ne '.') {
    $ErrorActionPreference = 'Stop'
    try {
        Invoke-Bootstrap $Action $Fake.IsPresent $Robot.IsPresent
    } catch {
        [Console]::Error.WriteLine("Error: $($_.Exception.Message)")
        exit 1
    }
}
