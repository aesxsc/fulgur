param(
    [Parameter(Mandatory)][string]$Installer,
    [Parameter(Mandatory)][string]$InputFile,
    [switch]$PathRegression
)
$PSNativeCommandUseErrorActionPreference = $true
$ErrorActionPreference = 'Stop'
$installerPath = (Resolve-Path -LiteralPath $Installer).Path
$inputPath = (Resolve-Path -LiteralPath $InputFile).Path
$destination = Join-Path $env:RUNNER_TEMP 'Fulgur'
$bin = Join-Path $destination 'bin'
$cli = Join-Path $bin 'fulgur.exe'
$env:PATH = "$env:SystemRoot/System32;$env:SystemRoot"
Remove-Item Env:CUDA_PATH -ErrorAction SilentlyContinue
$machineEnvironment = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey(
    'SYSTEM\CurrentControlSet\Control\Session Manager\Environment', [bool]$PathRegression)
$userEnvironment = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', [bool]$PathRegression)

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
    $process = Start-Process (Join-Path $destination 'Uninstall.exe') -ArgumentList '/S' -Wait -PassThru
    if ($process.ExitCode -ne 0 -or (Test-Path -LiteralPath $cli)) {
        throw 'The installer did not remove the CLI.'
    }
}

$savedMachine = Read-PathState $machineEnvironment
if (!$userEnvironment -and $PathRegression) {
    $userEnvironment = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
}
$savedUser = if ($userEnvironment) { Read-PathState $userEnvironment }
try {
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
    fulgur.exe -q --backend auto -l high -o packed.fg $inputPath
    fulgur.exe -q -d -o restored.md packed.fg
    fc.exe /b $inputPath restored.md
    Remove-Item packed.fg, restored.md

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
} finally {
    if ($PathRegression) {
        Restore-PathState $machineEnvironment $savedMachine
        Restore-PathState $userEnvironment $savedUser
    }
    $machineEnvironment.Dispose()
    if ($userEnvironment) { $userEnvironment.Dispose() }
}
