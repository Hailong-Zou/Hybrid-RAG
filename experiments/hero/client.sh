#!/bin/sh
# One admitted trial, on the same machine as the already running server.
set -eu
umask 077
[ "$#" = 3 ] || { echo "usage: sh client.sh INPUT_DIR NEW_RESULT_DIR PORT" >&2; exit 2; }
input=$1
out=$2
port=$3
case "$port" in ''|*[!0-9]*) exit 2;; esac
[ "$port" -gt 0 ] && [ "$port" -le 65535 ] || exit 2
[ -s "$input/request.json" ] && [ -s "$input/models.ini" ] || exit 2
clock=$(dirname "$0")/monotonic
mkdir "$out"
cp "$input/request.json" "$input/models.ini" "$out/"
post() {
    status=$(curl -q --noproxy '*' --retry 0 --max-time "$4" -fsS \
        -H 'Content-Type: application/json' --data-binary "@$1" \
        -o "$2" -w '%{http_code}' "http://127.0.0.1:$port/$3")
    [ "$status" = 200 ] || { echo "unexpected HTTP $status" >&2; exit 1; }
}
if [ -s "$input/decode-template.json" ]; then
    "$clock" > "$out/d0-request-start.ns"
    post "$out/request.json" "$out/prefill.json" completion 165
    "$clock" > "$out/prefill-end.ns"
    handle=$(sed -n 's/.*"generation_handoff_handle"[ ]*:[ ]*\([0-9][0-9]*\).*/\1/p' "$out/prefill.json")
    case "$handle" in ''|0|*[!0-9]*) echo "invalid handoff" >&2; exit 1;; esac
    sed 's/"HANDLE"/'"$handle"'/' "$input/decode-template.json" > "$out/decode.json"
    "$clock" > "$out/decode-start.ns"
    post "$out/decode.json" "$out/response.json" completion 100
    "$clock" > "$out/d0-request-end.ns"
else
    post "$out/request.json" "$out/response.json" v1/rag 1800
fi
