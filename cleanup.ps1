$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath($PSScriptRoot)
$runtimeRoot = [IO.Path]::GetFullPath((Join-Path $projectRoot '.runtime'))

# Only processes whose executable is inside this repository's disposable runtime.
$owned = Get-CimInstance Win32_Process | Where-Object {
    $_.ExecutablePath -and $_.ExecutablePath.StartsWith(
        $runtimeRoot + [IO.Path]::DirectorySeparatorChar,
        [StringComparison]::OrdinalIgnoreCase
    )
}
foreach ($process in $owned) {
    Stop-Process -Id $process.ProcessId -Force -ErrorAction SilentlyContinue
}
$targets = @('.runtime', '.venv', '__pycache__', 'tests\__pycache__', '.pytest_cache', '.ruff_cache')
if (Test-Path -LiteralPath (Join-Path $projectRoot 'results')) {
    $targets += Get-ChildItem -LiteralPath (Join-Path $projectRoot 'results') -Directory | ForEach-Object {
        Join-Path (Join-Path 'results' $_.Name) 'logs'
    }
}
foreach ($name in $targets) {
    $target = [IO.Path]::GetFullPath((Join-Path $projectRoot $name))
    if (-not $target.StartsWith($projectRoot + [IO.Path]::DirectorySeparatorChar,
                               [StringComparison]::OrdinalIgnoreCase)) {
        throw "Cleanup target outside repository: $target"
    }
    if (Test-Path -LiteralPath $target) {
        $resolved = (Resolve-Path -LiteralPath $target).Path
        if ($resolved -ne $target) { throw "Unexpected cleanup path: $resolved" }
        Remove-Item -LiteralPath $target -Recurse -Force
        Write-Host "Removed $name"
    }
}
Write-Host 'Code, prompts, download lock and measurement results have been preserved.'
