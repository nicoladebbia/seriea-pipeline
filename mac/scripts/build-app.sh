#!/bin/zsh
# Builds build/SerieAI.app (the dashboard in a native window, see mac/CLAUDE.md) and optionally installs it.
#   scripts/build-app.sh            build only
#   scripts/build-app.sh --install  also copy to /Applications (a running copy is quit first and reopened)
#   scripts/build-app.sh --dock     --install, and add it to the Dock if it is not there yet
# Same shape as media-platform/mac/scripts/build-app.sh (Hub.app).
set -euo pipefail
cd "$(dirname "$0")/.."
install=0; dock=0
for arg in "$@"; do
  case "$arg" in
    --install) install=1 ;;
    --dock) install=1; dock=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done
id=com.seriea-pipeline.mac
app=build/SerieAI.app
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
swiftc -O -swift-version 6 -target "$(uname -m)-apple-macos15.0" -o "$app/Contents/MacOS/SerieAI" Sources/main.swift

# the icon: the dashboard's own (web/static/icons/icon-512.png), at every size macOS asks for
iconset="$(mktemp -d)/AppIcon.iconset"; mkdir -p "$iconset"
src=../web/static/icons/icon-512.png
for s in 16 32 128 256 512; do
  sips -z $s $s "$src" --out "$iconset/icon_${s}x${s}.png" >/dev/null
  d=$((s * 2)); (( d > 512 )) && d=512
  sips -z $d $d "$src" --out "$iconset/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$iconset" -o "$app/Contents/Resources/AppIcon.icns"

build="$(git rev-list --count HEAD 2>/dev/null || echo 1)"
sed "s/__BUILD__/$build/" Resources/Info.plist > "$app/Contents/Info.plist"
plutil -lint -s "$app/Contents/Info.plist"
codesign --force --sign - --identifier "$id" "$app"
codesign --verify --strict "$app"
echo "built $PWD/$app"

if (( install )); then
  target=/Applications/SerieAI.app
  if [[ -e "$target" ]]; then
    existing="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$target/Contents/Info.plist" 2>/dev/null || true)"
    [[ "$existing" == "$id" ]] || { echo "$target is a different app ($existing): not touching it" >&2; exit 1; }
  fi
  was_running=0
  if pgrep -f "^$target/Contents/MacOS/SerieAI" >/dev/null; then
    was_running=1
    osascript -e "tell application id \"$id\" to quit" >/dev/null 2>&1 || true
    for _ in {1..20}; do pgrep -f "^$target/Contents/MacOS/SerieAI" >/dev/null || break; sleep 0.25; done
  fi
  rm -rf "$target"; ditto "$app" "$target"; touch "$target"
  /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$target" >/dev/null 2>&1 || true
  echo "installed $target"
  if (( dock )); then
    tiles="$(defaults read com.apple.dock persistent-apps 2>/dev/null || true)"
    if [[ "$tiles" != *$id* ]]; then
      defaults write com.apple.dock persistent-apps -array-add \
        "<dict><key>tile-data</key><dict><key>file-data</key><dict><key>_CFURLString</key><string>file://$target/</string><key>_CFURLStringType</key><integer>15</integer></dict><key>bundle-identifier</key><string>$id</string></dict><key>tile-type</key><string>file-tile</string></dict>"
      killall Dock
      echo "added SerieAI to the Dock"
    fi
  fi
  (( was_running )) && open "$target" || true
fi
