param(
    [Parameter(Mandatory)][string]$Installer,
    [Parameter(Mandatory)][string]$InputFile,
    [switch]$PathRegression
)
if (!$IsWindows) {
    throw 'Run this regression in PowerShell 7 on a disposable Windows VM.'
}
$PSNativeCommandUseErrorActionPreference = $true
$ErrorActionPreference = 'Stop'
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
try {
    $principal = [Security.Principal.WindowsPrincipal]::new($identity)
    if (!$principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw 'Open an elevated PowerShell 7 terminal on the disposable Windows VM.'
    }
} finally {
    $identity.Dispose()
}
$installerPath = (Resolve-Path -LiteralPath $Installer).Path
$inputPath = (Resolve-Path -LiteralPath $InputFile).Path
$uninstallKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\Fulgur'
foreach ($hive in 'LocalMachine', 'CurrentUser') {
    foreach ($view in 'Registry64', 'Registry32') {
        $registry = [Microsoft.Win32.RegistryKey]::OpenBaseKey($hive, $view)
        try {
            $existing = $registry.OpenSubKey($uninstallKey)
            if ($existing) {
                $existing.Dispose()
                throw 'Fulgur is already registered. Use a clean Windows VM for this test.'
            }
        } finally {
            $registry.Dispose()
        }
    }
}

function Read-PathState($key) {
    $value = $key.GetValue('Path', $null, 'DoNotExpandEnvironmentNames')
    $kind = if ($null -ne $value) { $key.GetValueKind('Path') }
    return @{ Value = $value; Kind = $kind }
}

function Restore-PathState($key, $state) {
    if ($null -eq $state.Value) {
        $key.DeleteValue('Path', $false)
    } else {
        $key.SetValue('Path', $state.Value, $state.Kind)
    }
}

function Assert-PathState($key, $value, $kind) {
    $actual = Read-PathState $key
    if ($actual.Value -cne $value -or $actual.Kind -ne $kind) {
        throw "Unexpected PATH value or registry type under $($key.Name)."
    }
}

function Install-Fulgur {
    Write-Host 'Installing Fulgur silently'
    $process = Start-Process $installerPath -ArgumentList "/S /D=$destination" -Wait -PassThru
    if ($process.ExitCode -ne 0 -or !(Test-Path -LiteralPath $cli)) {
        throw "Installer failed with exit code $($process.ExitCode)."
    }
}

function Uninstall-Fulgur {
    Write-Host 'Uninstalling Fulgur silently'
    $process = Start-Process $uninstaller -ArgumentList '/S' -Wait -PassThru
    if ($process.ExitCode -ne 0 -or (Test-Path -LiteralPath $cli)) {
        throw 'The installer did not remove the CLI.'
    }
}

$machineEnvironment = $null
$userEnvironment = $null
$savedMachine = $null
$savedUser = $null
$oldPath = $env:PATH
$oldCudaPath = $env:CUDA_PATH
$scratch = Join-Path ([IO.Path]::GetTempPath()) "fulgur-installer-$([guid]::NewGuid())"
New-Item -ItemType Directory -Path $scratch | Out-Null
$destination = Join-Path $scratch 'Fulgur'
$bin = Join-Path $destination 'bin'
$cli = Join-Path $bin 'fulgur.exe'
$uninstaller = Join-Path $destination 'Uninstall.exe'
$packed = Join-Path $scratch 'packed.fg'
$restored = Join-Path $scratch 'restored'
$completed = $false
try {
    Write-Host "Installer test workspace: $scratch"
    $machineEnvironment = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey(
        'SYSTEM\CurrentControlSet\Control\Session Manager\Environment', [bool]$PathRegression)
    $savedMachine = Read-PathState $machineEnvironment
    if ($PathRegression) {
        $userEnvironment = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
        $savedUser = Read-PathState $userEnvironment
    }
    $env:PATH = "$env:SystemRoot/System32;$env:SystemRoot"
    Remove-Item Env:CUDA_PATH -ErrorAction SilentlyContinue
    if ($PathRegression) {
        $fixture = '%SystemRoot%\Fulgur probe;;' + (('C:\Fulgur probe\' + ('x' * 64) + ';') * 30)
        $machineEnvironment.SetValue('Path', $fixture, 'ExpandString')
        $env:PATH += ";$fixture"
    }
    $before = Read-PathState $machineEnvironment
    $kind = if ($null -eq $before.Kind) { 'ExpandString' } else { $before.Kind }
    $installedPath = if ($before.Value) { "$($before.Value);$bin" } else { $bin }

    Install-Fulgur
    Assert-PathState $machineEnvironment $installedPath $kind
    if ($PathRegression) {
        Install-Fulgur
        Assert-PathState $machineEnvironment $installedPath $kind
    }

    Write-Host 'Checking an exact High preset roundtrip through PATH'
    $env:PATH = "$env:SystemRoot/System32;$env:SystemRoot;$bin"
    if ((Get-Command fulgur.exe -CommandType Application).Source -ne $cli) {
        throw 'The installed CLI could not be resolved through PATH.'
    }
    fulgur.exe -q --backend auto -l high -o $packed $inputPath
    fulgur.exe -q -d -o $restored $packed
    fc.exe /b $inputPath $restored

    if ($PathRegression) {
        $unrelated = 'C:\Unrelated PATH edit'
        $machineEnvironment.SetValue('Path', "$installedPath;$unrelated", $kind)
        Uninstall-Fulgur
        Assert-PathState $machineEnvironment "$($before.Value);$unrelated" $kind

        $preexisting = 'C:\Local tools;"' + $bin.ToUpperInvariant() + '\";'
        $machineEnvironment.SetValue('Path', $preexisting, 'String')
        $userEnvironment.SetValue('Path', $bin, 'String')
        Install-Fulgur
        Assert-PathState $machineEnvironment $preexisting 'String'
        Uninstall-Fulgur
        Assert-PathState $machineEnvironment $preexisting 'String'
        Assert-PathState $userEnvironment $bin 'String'
    } else {
        Uninstall-Fulgur
        Assert-PathState $machineEnvironment $before.Value $before.Kind
    }
    $completed = $true
} finally {
    try {
        if (!$completed -and (Test-Path -LiteralPath $uninstaller)) {
            try {
                Uninstall-Fulgur
            } catch {
                Write-Warning "Installer cleanup failed: $_"
            }
        }
        if ($PathRegression -and $savedUser) {
            Restore-PathState $userEnvironment $savedUser
        }
    } finally {
        try {
            if ($PathRegression -and $savedMachine) {
                Restore-PathState $machineEnvironment $savedMachine
            }
        } finally {
            $env:PATH = $oldPath
            $env:CUDA_PATH = $oldCudaPath
            if ($machineEnvironment) { $machineEnvironment.Dispose() }
            if ($userEnvironment) { $userEnvironment.Dispose() }
            if ($completed -or !(Test-Path -LiteralPath $destination)) {
                Remove-Item -LiteralPath $scratch -Recurse -Force
            } else {
                Write-Warning "Installer test files retained at $scratch. Restore the VM snapshot before retrying."
            }
        }
    }
}
