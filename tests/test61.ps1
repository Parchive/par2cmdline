#!/usr/bin/env pwsh
# Test 61: Find blocks away from their offset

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

    Write-Banner "Find blocks at odd offsets, shared by two targets, in a target and an extra file"

    # Twelve 4 KiB blocks and a short last block, twice over, so that every block
    # belongs to two target files. There are no recovery blocks, so the repair
    # needs every block of both files to be found.
    $orig = Get-RandomBytes 50001
    [System.IO.File]::WriteAllBytes((Join-Path $runDir "data.bin.orig"), $orig)
    Copy-Item "data.bin.orig" "data.bin"
    Copy-Item "data.bin.orig" "copy.bin"

    $create = Invoke-Par2 -Arguments @("c", "-q", "-q", "-s4096", "-c0", "set.par2", "data.bin", "copy.bin") -ReturnObject
    if ($create.ExitCode -ne 0) {
        Exit-TestWithError "could not create test recovery set"
    }

    # data.bin is shifted 1001 bytes in place, and copy.bin 333 bytes into an
    # extra file
    [System.IO.File]::WriteAllBytes((Join-Path $runDir "data.bin"), [byte[]]((Get-RandomBytes 1001) + $orig))
    [System.IO.File]::WriteAllBytes((Join-Path $runDir "x.dat"), [byte[]]((Get-RandomBytes 333) + $orig))
    Remove-Item "copy.bin"

    $repair = Invoke-Par2 -Arguments @("r", "-q", "set.par2", "x.dat") -ReturnObject
    if ($repair.ExitCode -ne 0) {
        Write-Host ($repair.StdOut + $repair.StdErr)
        Exit-TestWithError "repair from shifted blocks failed"
    }

    if (-not (Compare-Files "data.bin" "data.bin.orig")) {
        Exit-TestWithError "data.bin does not match the original"
    }
    if (-not (Compare-Files "copy.bin" "data.bin.orig")) {
        Exit-TestWithError "copy.bin does not match the original"
    }

    Remove-Item "set*.par2", "data.bin", "copy.bin", "x.dat", "data.bin.1" -ErrorAction SilentlyContinue

    Write-Banner "Skip ahead with -N, just short of and just reaching a block"

    # Ten 4 KiB blocks with the first 3096 bytes trimmed off, so the second block
    # is 1000 bytes in. A leaway of 1000 searches the first 1000 offsets before it
    # skips ahead, and each skip lands one byte short of the next block, while a
    # leaway of 1001 reaches the block at offset 1000.
    $orig = Get-RandomBytes 40960
    [System.IO.File]::WriteAllBytes((Join-Path $runDir "data.bin.orig"), $orig)
    Copy-Item "data.bin.orig" "data.bin"

    $create = Invoke-Par2 -Arguments @("c", "-q", "-q", "-s4096", "-c1", "set.par2", "data.bin") -ReturnObject
    if ($create.ExitCode -ne 0) {
        Exit-TestWithError "could not create test recovery set"
    }

    [System.IO.File]::WriteAllBytes((Join-Path $runDir "data.bin"), [byte[]]$orig[3096..($orig.Length - 1)])

    $repair = Invoke-Par2 -Arguments @("r", "-q", "-N", "-S1000", "set.par2") -ReturnObject
    if ($repair.ExitCode -eq 0) {
        Write-Host ($repair.StdOut + $repair.StdErr)
        Exit-TestWithError "repair should not be possible with skip leaway set to 1000"
    }

    $repair = Invoke-Par2 -Arguments @("r", "-q", "-N", "-S1001", "set.par2") -ReturnObject
    if ($repair.ExitCode -ne 0) {
        Write-Host ($repair.StdOut + $repair.StdErr)
        Exit-TestWithError "repair should be possible with skip leaway set to 1001"
    }

    if (-not (Compare-Files "data.bin" "data.bin.orig")) {
        Exit-TestWithError "data.bin does not match the original"
    }

    Write-Host "Blocks away from their offset found"

    Complete-Test
    exit 0
}
catch {
    Write-Host "ERROR: $_" -ForegroundColor Red
    Complete-Test
    exit 1
}
