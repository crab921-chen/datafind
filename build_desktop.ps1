$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$packages = Join-Path $projectRoot '.desktop-packages'
$frontend = Join-Path $projectRoot 'frontend'
$dist = Join-Path $frontend 'dist'
$env:PYTHONPATH = $packages

Push-Location $frontend
try {
    npm run build
    if ($LASTEXITCODE -ne 0) { throw 'Vue 构建失败' }
} finally {
    Pop-Location
}

if (-not (Test-Path (Join-Path $packages 'PyInstaller'))) {
    py -3.13 -m pip install --target $packages pywebview pyinstaller
    if ($LASTEXITCODE -ne 0) { throw '桌面依赖安装失败' }
}

Push-Location $projectRoot
try {
    py -3.13 -m PyInstaller --onefile --console --hide-console hide-early --noconfirm `
        --name '数据挖掘实验平台' --distpath $projectRoot `
        --workpath (Join-Path $projectRoot 'build\desktop') `
        --specpath (Join-Path $projectRoot 'build\desktop') `
        --paths $packages --collect-all webview --collect-all xgboost `
        --add-data "$dist;frontend\dist" (Join-Path $projectRoot 'desktop_app.py')
    if ($LASTEXITCODE -ne 0) { throw '桌面程序打包失败' }
} finally {
    Pop-Location
}
