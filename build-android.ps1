# Builds the Android cdylib for every ABI Mihon packages and installs it into
# the app as libmanhwa_translate.so, which is the name PageTranslator loads.
#
#   $env:ANDROID_NDK_HOME = "C:\path\to\android-ndk-r29"
#   .\build-android.ps1
param(
    [string]$AppJniLibs = (Join-Path $PSScriptRoot "..\mihon\app\src\main\jniLibs")
)

$ErrorActionPreference = "Stop"

if (-not $env:ANDROID_NDK_HOME -and -not $env:ANDROID_NDK_ROOT) {
    throw "Set ANDROID_NDK_HOME to an NDK r26 or newer."
}

$staging = Join-Path $PSScriptRoot "target\jniLibs"
$abis = @("arm64-v8a", "armeabi-v7a", "x86", "x86_64")

$targets = $abis | ForEach-Object { "-t", $_ }
& cargo ndk @targets --platform 26 -o $staging build --release --features android
if ($LASTEXITCODE -ne 0) {
    throw "cargo ndk failed"
}

foreach ($abi in $abis) {
    $built = Join-Path $staging "$abi\libmanhwa_translator.so"
    if (-not (Test-Path $built)) {
        throw "missing build output for $abi"
    }
    $destination = Join-Path $AppJniLibs $abi
    New-Item -ItemType Directory -Force -Path $destination | Out-Null
    Copy-Item -Force $built (Join-Path $destination "libmanhwa_translate.so")
    Write-Output "$abi installed"
}
