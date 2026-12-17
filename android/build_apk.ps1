$ErrorActionPreference = "Stop"
$ROOT = "d:\Android\llm-slicer\android"
$BT   = "D:\AndroidSdk\build-tools\36.0.0"
$PLAT = "D:\AndroidSdk\platforms\android-34\android.jar"
$JDK  = "C:\Program Files\Java\jdk-24\bin"
$B    = "$ROOT\build"
$env:JAVA_HOME = "C:\Program Files\Java\jdk-24"

Remove-Item $B -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force "$B\gen", "$B\classes", "$B\dex" | Out-Null

& "$BT\aapt2.exe" compile --dir "$ROOT\app\src\main\res" -o "$B\res.zip"
if ($LASTEXITCODE -ne 0) { throw "aapt2 compile 失败" }

& "$BT\aapt2.exe" link -o "$B\base.apk" -I $PLAT `
    --manifest "$ROOT\app\src\main\AndroidManifest.xml" `
    -R "$B\res.zip" --java "$B\gen" `
    --min-sdk-version 24 --target-sdk-version 34 `
    --version-code 1 --version-name 1.0 --auto-add-overlay
if ($LASTEXITCODE -ne 0) { throw "aapt2 link 失败" }

& "$JDK\javac.exe" --release 17 -XDstringConcat=inline -encoding UTF-8 -cp $PLAT -d "$B\classes" `
    "$B\gen\com\example\llmedge\R.java" `
    "$ROOT\app\src\main\java\com\example\llmedge\MainActivity.java"
if ($LASTEXITCODE -ne 0) { throw "javac 失败" }

$classes = Get-ChildItem "$B\classes" -Recurse -Filter *.class | ForEach-Object { $_.FullName }
& "$BT\d8.bat" --lib $PLAT --min-api 24 --output "$B\dex" $classes
if ($LASTEXITCODE -ne 0) { throw "d8 失败" }

Copy-Item "$B\base.apk" "$B\app.apk" -Force
& "$JDK\jar.exe" uf "$B\app.apk" -C "$B\dex" classes.dex
if ($LASTEXITCODE -ne 0) { throw "jar 打包 dex 失败" }

& "$BT\zipalign.exe" -f 4 "$B\app.apk" "$B\app.aligned.apk"
if ($LASTEXITCODE -ne 0) { throw "zipalign 失败" }

& "$BT\apksigner.bat" sign --ks "$env:USERPROFILE\.android\debug.keystore" `
    --ks-pass pass:android --key-pass pass:android --ks-key-alias androiddebugkey `
    --out "$ROOT\app-debug.apk" "$B\app.aligned.apk"
if ($LASTEXITCODE -ne 0) { throw "apksigner 失败" }

"OK -> $ROOT\app-debug.apk  (" + [math]::Round((Get-Item "$ROOT\app-debug.apk").Length / 1KB) + " KB)"
