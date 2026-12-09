#!/usr/bin/env bash
# Package a self-contained Apple silicon model development environment.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
output="${1:-$root/dist}"
build_python="${NIL_BUILD_PYTHON:-python3}"
if [[ "$(uname -s)-$(uname -m)" != Darwin-arm64 ]]; then
  echo "Run this packager on an Apple silicon Mac." >&2
  exit 1
fi
mkdir -p "$output"
output="$(cd "$output" && pwd)"
stage="$(mktemp -d "${TMPDIR:-/tmp}/nil-macos.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
app="$stage/image/NIL SDK.app"
resources="$app/Contents/Resources"
mkdir -p "$app/Contents/MacOS" "$resources/bin" "$resources/examples" "$stage/wheels"

python_url='https://github.com/astral-sh/python-build-standalone/releases/download/20261123/cpython-3.12.16%2B20261123-aarch64-apple-darwin-install_only.tar.gz'
python_digest='4068a8a2355083e29f84138c1c6ce70654e5833424bbe79e63289031a11fd8b2'
curl -fL --retry 3 --connect-timeout 15 "$python_url" -o "$stage/python.tar.gz"
printf '%s  %s\n' "$python_digest" "$stage/python.tar.gz" | shasum -a 256 -c -
tar -xzf "$stage/python.tar.gz" -C "$resources"
"$build_python" -m pip wheel --no-deps --wheel-dir "$stage/wheels" "$root"
wheel=("$stage/wheels/"*.whl)
"$build_python" "$root/scripts/verify_core_install.py" "${wheel[0]}"
python="$resources/python/bin/python3.12"
"$python" -m pip install --disable-pip-version-check --no-compile --only-binary=:all: \
  "${wheel[0]}[classical,generative]" 'torch==2.15.0'
"$python" -m pip check
"$python" -m pip list --format=json > "$resources/packages.json"
printf '%s\n%s\n' "$python_url" "$python_digest" > "$resources/python-source.txt"
version="$("$python" -c 'from importlib.metadata import version; print(version("nil-sdk"))')"

cp "$root/README.md" "$root/LICENSE" "$resources/"
cp "$root/docs/NEURAL_RL.md" "$resources/"
cp "$root/nil-sdk/examples/compiled_training.py" "$resources/examples/"
cat > "$resources/bin/nil-python" <<'LAUNCHER'
#!/bin/bash
set -euo pipefail
resources="$(cd "$(dirname "$0")/.." && pwd)"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export NIL_EXAMPLES="$resources/examples"
exec "$resources/python/bin/python3.12" "$@"
LAUNCHER
cat > "$resources/bin/nil" <<'LAUNCHER'
#!/bin/bash
set -euo pipefail
exec "$(dirname "$0")/nil-python" -m nil "$@"
LAUNCHER
cat > "$resources/Start NIL.command" <<'LAUNCHER'
#!/bin/bash
set -euo pipefail
resources="$(cd "$(dirname "$0")" && pwd)"
export PATH="$resources/bin:$PATH"
export NIL_EXAMPLES="$resources/examples"
printf '%s\n' 'NIL SDK' '  nil models' '  nil demo' '  nil-python "$NIL_EXAMPLES/compiled_training.py"'
cd "$HOME"
exec /bin/zsh -f -i
LAUNCHER
chmod +x "$resources/bin/nil" "$resources/bin/nil-python" "$resources/Start NIL.command"
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>studio.nelo.nil-sdk</string>
  <key>CFBundleName</key><string>NIL SDK</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>nil-sdk-launcher</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
</dict></plist>
PLIST

cat > "$stage/launcher.c" <<'C'
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int main(void) {
    char executable[PATH_MAX];
    uint32_t capacity = sizeof executable;
    if (_NSGetExecutablePath(executable, &capacity) != 0) return 1;
    char *filename = strrchr(executable, '/');
    if (!filename) return 1;
    *filename = '\0';
    char command[PATH_MAX];
    int length = snprintf(command, sizeof command, "%s/../Resources/Start NIL.command", executable);
    if (length < 0 || (size_t)length >= sizeof command) return 1;
    execl("/usr/bin/open", "open", "-a", "Terminal", command, (char *)0);
    perror("Could not open Terminal");
    return 1;
}
C
clang -Wall -Wextra -mmacosx-version-min=14.0 "$stage/launcher.c" -o "$app/Contents/MacOS/nil-sdk-launcher"
(
  cd "$stage"
  "$resources/bin/nil" doctor > doctor.json
  "$resources/bin/nil-python" "$resources/examples/compiled_training.py" --device cpu
)
ln -s /Applications "$stage/image/Applications"
codesign --force --sign - "$app"
codesign --verify --strict "$app"
artifact="$stage/NIL-SDK-$version-macos-arm64.dmg"
hdiutil create -quiet -volname "NIL SDK" -srcfolder "$stage/image" -format UDZO "$artifact"
hdiutil verify "$artifact"
mv "$artifact" "$output/"
shasum -a 256 "$output/$(basename "$artifact")"
