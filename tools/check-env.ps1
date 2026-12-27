<#
Checks the build environment Nebula expects. It only reads; it changes nothing.

  powershell -ExecutionPolicy Bypass -File tools\check-env.ps1
#>
param(
    [string]$Compiler  = 'C:/msys64/mingw64/bin/g++.exe',
    [string]$Sdl       = 'C:/libs/SDL3',
    [string]$VulkanSdk = $env:VULKAN_SDK
)

$script:problems = 0

function Check([string]$What, [bool]$Ok, [string]$Fix) {
    if ($Ok) { Write-Host "  ok    $What"; return }
    Write-Host "  FAIL  $What" -ForegroundColor Red
    Write-Host "        $Fix"
    $script:problems++
}

function Has([string]$Root, [string]$Relative) {
    return Test-Path (Join-Path $Root $Relative)
}

Write-Host 'Toolchain'
Check "compiler $Compiler" (Test-Path $Compiler) 'Install it in MSYS2: pacman -S mingw-w64-x86_64-gcc'
if (Test-Path $Compiler) {
    $bin = Split-Path $Compiler
    $env:PATH = $bin + [IO.Path]::PathSeparator + $env:PATH
    Write-Host "        g++ $(& $Compiler -dumpfullversion)"
    Check 'mingw32-make' ((Has $bin 'mingw32-make.exe')) 'pacman -S mingw-w64-x86_64-make'
}
$cmake = Get-Command cmake -ErrorAction SilentlyContinue
Check 'cmake on PATH' ($null -ne $cmake) 'Install CMake 3.25 or newer'
if ($cmake) { Write-Host "        $((& cmake --version)[0])" }

Write-Host "SDL3 in $Sdl"
$msvc = (Has $Sdl 'lib/x64/SDL3.lib')
Check 'not the Visual C++ package' (-not $msvc) `
    'This is SDL3-devel-*-VC. Download SDL3-devel-*-mingw and copy the CONTENTS of x86_64-w64-mingw32 here.'
foreach ($file in 'include/SDL3/SDL.h', 'lib/libSDL3.dll.a', 'bin/SDL3.dll', 'lib/cmake/SDL3/SDL3Config.cmake') {
    Check $file (Has $Sdl $file) 'Copy the CONTENTS of x86_64-w64-mingw32 (from SDL3-devel-*-mingw) here.'
}
if (Has $Sdl 'include/SDL3/SDL_version.h') {
    $text = Get-Content -Raw (Join-Path $Sdl 'include/SDL3/SDL_version.h')
    $parts = foreach ($name in 'MAJOR', 'MINOR', 'MICRO') {
        [regex]::Match($text, "#define\s+SDL_${name}_VERSION\s+(\d+)").Groups[1].Value
    }
    Write-Host "        header version $($parts -join '.')"
}

Write-Host "Vulkan SDK in $VulkanSdk"
if (-not $VulkanSdk -or -not (Test-Path $VulkanSdk)) {
    Check 'VULKAN_SDK is set' $false 'Reinstall the LunarG SDK, then open a NEW terminal.'
} else {
    Check 'vulkan_raii.hpp' (Has $VulkanSdk 'Include/vulkan/vulkan_raii.hpp') 'Reinstall the SDK.'
    Check 'vulkan-1.lib (CMake detection only, never linked)' (Has $VulkanSdk 'Lib/vulkan-1.lib') 'Reinstall the SDK.'
    Check 'GLM headers' (Has $VulkanSdk 'Include/glm/glm.hpp') 'Run the SDK maintenance tool and add the GLM component.'
    Check 'glslc (needed from milestone 2)' (Has $VulkanSdk 'Bin/glslc.exe') 'Reinstall the SDK.'
    Check 'validation layer' (Has $VulkanSdk 'Bin/VkLayer_khronos_validation.dll') 'Reinstall the SDK.'

    Write-Host 'GPU'
    $info = Join-Path $VulkanSdk 'Bin/vulkaninfoSDK.exe'
    if (Test-Path $info) {
        & $info --summary 2>$null | Select-String 'deviceName|apiVersion|driverInfo' |
            ForEach-Object { Write-Host "        $($_.Line.Trim())" }
        Write-Host '        Nebula needs a device with apiVersion 1.3 or newer.'
    } else {
        Write-Host '        vulkaninfoSDK.exe not found; the app prints every GPU at startup.'
    }
}

Write-Host ''
if ($script:problems -eq 0) { Write-Host 'Environment looks good.' -ForegroundColor Green; exit 0 }
Write-Host "$($script:problems) problem(s) found." -ForegroundColor Red
exit 1
