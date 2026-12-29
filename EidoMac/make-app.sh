#!/bin/bash
# Builds Eido.app next to this script. Needs Xcode or its command-line tools.
set -euo pipefail
cd "$(dirname "$0")"
swift build -c release --product Eido
BIN="$(swift build -c release --show-bin-path)"
APP="Eido.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN/Eido" "$APP/Contents/MacOS/Eido"
cp ../test/iris.csv ../test/Elongation_tiny_regression.csv "$APP/Contents/Resources/"
ICONS="$(mktemp -d)/Eido.iconset"
mkdir -p "$ICONS"
for S in 16 32 128 256 512; do
  sips -z $S $S Assets/icon.png --out "$ICONS/icon_${S}x${S}.png" >/dev/null
  sips -z $((S * 2)) $((S * 2)) Assets/icon.png --out "$ICONS/icon_${S}x${S}@2x.png" >/dev/null
done
iconutil -c icns "$ICONS" -o "$APP/Contents/Resources/Eido.icns" || echo "Icon skipped"
cat > "$APP/Contents/Info.plist" <<'P'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>Eido</string>
<key>CFBundleDisplayName</key><string>Eido</string>
<key>CFBundleIdentifier</key><string>com.eidodata.eido</string>
<key>CFBundleExecutable</key><string>Eido</string>
<key>CFBundleIconFile</key><string>Eido</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>1.0</string>
<key>CFBundleVersion</key><string>1</string>
<key>LSMinimumSystemVersion</key><string>14.4</string>
<key>NSHighResolutionCapable</key><true/>
<key>UTExportedTypeDeclarations</key><array><dict>
<key>UTTypeIdentifier</key><string>com.eidodata.eido.model</string>
<key>UTTypeDescription</key><string>Eido Model</string>
<key>UTTypeConformsTo</key><array><string>public.data</string></array>
<key>UTTypeTagSpecification</key><dict><key>public.filename-extension</key><array><string>eidomodel</string></array></dict>
</dict></array>
<key>CFBundleDocumentTypes</key><array>
<dict><key>CFBundleTypeName</key><string>Eido Model</string><key>CFBundleTypeRole</key><string>Editor</string><key>LSHandlerRank</key><string>Owner</string>
<key>LSItemContentTypes</key><array><string>com.eidodata.eido.model</string></array></dict>
<dict><key>CFBundleTypeName</key><string>Data Table</string><key>CFBundleTypeRole</key><string>Viewer</string><key>LSHandlerRank</key><string>Alternate</string>
<key>LSItemContentTypes</key><array><string>public.comma-separated-values-text</string><string>public.tab-separated-values-text</string><string>org.openxmlformats.spreadsheetml.sheet</string></array></dict>
</array>
</dict></plist>
P
codesign --force -s - "$APP"
echo "Built $PWD/$APP"
