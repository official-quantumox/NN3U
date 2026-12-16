set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CPP_DIR="$ROOT_DIR/dataloader/cpp"

if command -v cmake >/dev/null 2>&1; then
    mkdir -p "$CPP_DIR/build"
    cmake -S "$CPP_DIR" -B "$CPP_DIR/build" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$CPP_DIR/build" --config Release -j
else
    EXT="so"
    EXTRA_LDFLAGS=""
    case "$(uname -s)" in
        Darwin) EXT="dylib" ;;
        MINGW*|MSYS*|CYGWIN*)
            EXT="dll"
            EXTRA_LDFLAGS="-static -static-libgcc -static-libstdc++"
            ;;
    esac
    g++ -std=c++20 -O3 -Wall -Wextra -fPIC -shared -fvisibility=hidden \
        -I"$CPP_DIR" -I"$CPP_DIR/lib" \
        "$CPP_DIR/dataloader_c_api.cpp" \
        -o "$ROOT_DIR/dataloader/libnn3u_dataloader.$EXT" $EXTRA_LDFLAGS -pthread
fi
