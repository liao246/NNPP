param(
    # The module name must match the filename: tb/<Testbench>.sv.
    [ValidatePattern('^[A-Za-z_][A-Za-z0-9_]*$')]
    [string]$Testbench = 'tb_requant_relu',
    [string]$VivadoBin = 'C:\2026.1\Vivado\bin'
)

$ErrorActionPreference = 'Stop'

$testbenchFile = Join-Path $PSScriptRoot "tb\$Testbench.sv"
if (-not (Test-Path $testbenchFile)) {
    throw "Testbench not found: $testbenchFile"
}

# Compile all RTL modules so each testbench can use whichever modules it needs.
$designFiles = @(Get-ChildItem (Join-Path $PSScriptRoot 'rtl') -Filter '*.sv' -File |
    Sort-Object Name | Select-Object -ExpandProperty FullName)

# Each testbench gets its own folder for simulator files and logs.
$buildDir = Join-Path $PSScriptRoot "build\$Testbench"
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null

# Stage generated ROM files beside the simulator so $readmemh can find them.
$romDir = Join-Path $PSScriptRoot 'data\rom'
if (Test-Path $romDir) {
    Get-ChildItem $romDir -Filter '*.hex' -File | Copy-Item -Destination $buildDir -Force
}

# The top-level testbench reads its golden vectors using data/ref_img*.txt.
$referenceDir = Join-Path $buildDir 'data'
New-Item -ItemType Directory -Force -Path $referenceDir | Out-Null
Get-ChildItem (Join-Path $PSScriptRoot 'data') -Filter 'ref_img*.txt' -File |
    Copy-Item -Destination $referenceDir -Force

Push-Location $buildDir
try {
    # Step 1: compile the RTL and the selected testbench.
    & "$VivadoBin\xvlog.bat" -sv @designFiles $testbenchFile
    if ($LASTEXITCODE -ne 0) { throw 'Compilation failed.' }

    # Step 2: use the selected testbench as the simulation's top module.
    & "$VivadoBin\xelab.bat" $Testbench -s test_sim
    if ($LASTEXITCODE -ne 0) { throw 'Simulation build failed.' }

    # Step 3: run until the testbench reaches $finish or $fatal.
    & "$VivadoBin\xsim.bat" test_sim -runall -log simulation.log
    if ($LASTEXITCODE -ne 0) { throw 'Simulation failed.' }

    # Also catch testbench $error messages if the simulator returns success.
    $testErrors = Select-String -Path simulation.log -Pattern '^\s*(Error|Fatal)(:|\s*\[)'
    if ($testErrors) { throw "Simulation reported errors. See $buildDir\simulation.log" }

    Write-Host "$Testbench completed without reported errors."
}
finally {
    Pop-Location
}
