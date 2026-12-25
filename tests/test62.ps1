#!/usr/bin/env pwsh
# Test 62: Repair a damaged file if one of its blocks is all zeros

$ErrorActionPreference = "Stop"

# Source common test functions
. (Join-Path $PSScriptRoot "testfuncs.ps1")

$testname = [System.IO.Path]::GetFileNameWithoutExtension($MyInvocation.MyCommand.Name)

function Get-RandomBytes {
    param([int]$Count)

    $bytes = New-Object byte[] $Count
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    $rng.GetBytes($bytes)
    $rng.Dispose()
    return ,$bytes
}

try {
    Initialize-Test -TestName $testname
    $runDir = $PWD.Path

    Write-Banner "Repair a damaged file if one of its blocks is all zeros"

    # Eight 1 MiB blocks, the third one is empty.
    $orig = Get-RandomBytes 8388608
    [Array]::Clear($orig, 2097152, 1048576)
    [System.IO.File]::WriteAllBytes((Join-Path $runDir "data.bin.orig"), $orig)
    Copy-Item "data.bin.orig" "data.bin"

    $create = Invoke-Par2 -Arguments @("c", "-q", "-q", "-s1048576", "-c4", "set.par2", "data.bin") -ReturnObject
    if ($create.ExitCode -ne 0) {
        Exit-TestWithError "could not create test recovery set"
    }

    # Only the first 4.5 MiB are left, the rest is zeros. Computing the hash of a
    # block at each of these offsets would take more than an hour.
    [Array]::Clear($orig, 4718592, 3670016)
    [System.IO.File]::WriteAllBytes((Join-Path $runDir "data.bin"), $orig)

    $repair = Invoke-Par2 -Arguments @("r", "-q", "set.par2") -ReturnObject
    if ($repair.ExitCode -ne 0) {
        Write-Host ($repair.StdOut + $repair.StdErr)
        Exit-TestWithError "repair of the damaged file failed"
    }

    if (-not (Compare-Files "data.bin" "data.bin.orig")) {
        Exit-TestWithError "data.bin does not match the original"
    }

    Write-Host "File with an empty block repaired"

    Complete-Test
    exit 0
}
catch {
    Write-Host "ERROR: $_" -ForegroundColor Red
    Complete-Test
    exit 1
}
