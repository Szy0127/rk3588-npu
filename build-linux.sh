#!/bin/bash
# Build script for Linux aarch64 (statically linked)

set -e

BUILD_DIR="build-linux"
CROSS_FILE="linux-aarch64-cross-file.txt"

# Check if cross file exists
if [ ! -f "$CROSS_FILE" ]; then
    echo "Error: Cross file not found: $CROSS_FILE"
    echo "Please ensure aarch64 cross toolchain (e.g. aarch64-linux-gnu-gcc) is installed."
    exit 1
fi

echo "Cleaning previous build..."
rm -rf "$BUILD_DIR"

echo "Configuring Meson build for Linux aarch64 (static linking)..."
meson setup "$BUILD_DIR" \
    --cross-file "$CROSS_FILE" \
    --buildtype release \
    -Ddefault_library=static

echo "Building..."
cd "$BUILD_DIR"
ninja

echo ""
echo "Build completed successfully!"
echo "Static executables (matmul_*) in $BUILD_DIR:"
find . -type f -perm -u+x -name "matmul_*" | head -10

