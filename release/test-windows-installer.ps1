param(
    [Parameter(Mandatory)][string]$Installer,
    [Parameter(Mandatory)][string]$InputFile
)
$PSNativeCommandUseErrorActionPreference = $true
$ErrorActionPreference = 'Stop'
$installerPath = (Resolve-Path -LiteralPath $Installer).Path
$inputPath = (Resolve-Path -LiteralPath $InputFile).Path
$destination = Join-Path $env:RUNNER_TEMP 'Fulgur'
$env:PATH = "$env:SystemRoot/System32;$env:SystemRoot"
Remove-Item Env:CUDA_PATH -ErrorAction SilentlyContinue
Write-Host 'Installing Fulgur silently'
$process = Start-Process $installerPath -ArgumentList "/S /D=$destination" -Wait -PassThru
if ($process.ExitCode -ne 0) { throw "Installer exited with $($process.ExitCode)" }
$cli = Join-Path $destination 'bin/fulgur.exe'
Write-Host 'Checking an exact High preset roundtrip'
& $cli -q --backend auto -l high -o packed.fg $inputPath
& $cli -q -d -o restored.md packed.fg
fc.exe /b $inputPath restored.md
Remove-Item packed.fg, restored.md
Write-Host 'Uninstalling Fulgur silently'
$process = Start-Process (Join-Path $destination 'Uninstall.exe') -ArgumentList '/S' -Wait -PassThru
if ($process.ExitCode -ne 0 -or (Test-Path -LiteralPath $cli)) {
  throw 'The installer did not remove the CLI.'
}
