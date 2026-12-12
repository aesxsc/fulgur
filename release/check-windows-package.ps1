param([Parameter(Mandatory)][string]$Package)

$ErrorActionPreference = 'Stop'
$artifact = Get-Item -LiteralPath $Package
$sidecar = "$($artifact.FullName).sha256"
if (!(Test-Path -LiteralPath $sidecar -PathType Leaf)) {
    throw "Missing SHA-256 checksum file for $($artifact.Name)"
}
$entry = Get-Content -LiteralPath $sidecar -Raw
if (!$entry -or $entry -notmatch '^([a-fA-F0-9]{64})  ([^\r\n]+)(?:\r?\n)?\z' -or $Matches[2] -cne $artifact.Name) {
    throw "Invalid SHA-256 checksum entry for $($artifact.Name)"
}
$expected = $Matches[1]
if ((Get-FileHash -LiteralPath $artifact.FullName -Algorithm SHA256).Hash -ne $expected) {
    throw "SHA-256 checksum mismatch for $($artifact.Name)"
}
Write-Host "$($artifact.Name): SHA-256 verified"
