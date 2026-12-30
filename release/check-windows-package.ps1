param([Parameter(Mandatory)][string]$Package)

$ErrorActionPreference = 'Stop'
$artifact = Get-Item -LiteralPath $Package
$sumsPath = Join-Path $artifact.DirectoryName 'SHA256SUMS'
if (!(Test-Path -LiteralPath $sumsPath -PathType Leaf)) {
    throw "Missing SHA256SUMS manifest in $($artifact.DirectoryName)"
}
$matchesFound = @(Get-Content -LiteralPath $sumsPath | Where-Object {
    $_ -cmatch '^([0-9a-f]{64})  ([^\r\n]+)$' -and $Matches[2] -ceq $artifact.Name
})
if ($matchesFound.Count -ne 1) {
    throw "Expected exactly one SHA256SUMS entry for $($artifact.Name)"
}
$expected = ($matchesFound[0] -split '  ', 2)[0]
$actual = (Get-FileHash -LiteralPath $artifact.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -cne $expected) {
    throw "SHA-256 checksum mismatch for $($artifact.Name)"
}
Write-Host "$($artifact.Name): SHA-256 verified"
