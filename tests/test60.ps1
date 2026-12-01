#!/usr/bin/env pwsh
# Test 60: Repair from extra files holding blocks that two targets share

$ErrorActionPreference = "Stop"

# Source common test functions
. (Join-Path $PSScriptRoot "testfuncs.ps1")

$testname = [System.IO.Path]::GetFileNameWithoutExtension($MyInvocation.MyCommand.Name)

try {
    Initialize-Test -TestName $testname
    $runDir = $PWD.Path

    Write-Banner "Repair from extra files holding blocks that two targets share"

    # Two files of five 4 KiB blocks, equal except for one byte in the last block
    $a = New-Object byte[] 20480
    for ($i = 0; $i -lt $a.Length; $i++) { $a[$i] = 7 }
    $b = $a.Clone()
    $a[19456] = 1
    $b[19456] = 2
    [System.IO.File]::WriteAllBytes((Join-Path $runDir "a.bin.orig"), $a)
    [System.IO.File]::WriteAllBytes((Join-Path $runDir "b.bin.orig"), $b)
    Copy-Item "a.bin.orig" "a.bin"
    Copy-Item "b.bin.orig" "b.bin"

    $create = Invoke-Par2 -Arguments @("c", "-q", "-q", "-s4096", "-c0", "set.par2", "a.bin", "b.bin") -ReturnObject
    if ($create.ExitCode -ne 0) {
        Exit-TestWithError "could not create test recovery set"
    }
    Remove-Item "a.bin", "b.bin"

    for ($run = 1; $run -le 20; $run++) {
        Copy-Item "b.bin.orig" "x1.dat"
        Copy-Item "a.bin.orig" "x2.dat"

        $repair = Invoke-Par2 -Arguments @("r", "-q", "-T2", "set.par2", "x1.dat", "x2.dat") -ReturnObject
        if ($repair.ExitCode -ne 0) {
            Write-Host ($repair.StdOut + $repair.StdErr)
            Exit-TestWithError "repair failed on run $run"
        }

        if (-not (Compare-Files "a.bin" "a.bin.orig")) {
            Exit-TestWithError "a.bin does not match the original on run $run"
        }
        if (-not (Compare-Files "b.bin" "b.bin.orig")) {
            Exit-TestWithError "b.bin does not match the original on run $run"
        }

        Remove-Item "a.bin", "b.bin", "x1.dat", "x2.dat" -ErrorAction SilentlyContinue
    }

    Write-Host "Extra files with shared blocks repaired on every run"

    Complete-Test
    exit 0
}
catch {
    Write-Host "ERROR: $_" -ForegroundColor Red
    Complete-Test
    exit 1
}
