param(
    [switch]$RequireWasm
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $native = cargo run -q -p premium-discount-sds --example det_vectors
    $nativePath = Join-Path $PSScriptRoot "org_xsd_det_vectors.native.txt"
    $native | Set-Content -Encoding utf8 $nativePath

    $wasmtime = Get-Command wasmtime -ErrorAction SilentlyContinue
    if (-not $wasmtime) {
        if ($RequireWasm) {
            throw "wasmtime is required for the OrgXSD cross-runtime gate"
        }
        Write-Host "[ORG-XSD] native vectors written; wasmtime not installed, wasm comparison skipped"
        exit 0
    }

    cargo build -q -p premium-discount-sds --example det_vectors --target wasm32-wasip1
    $wasm = & $wasmtime.Path (Join-Path $root "target/wasm32-wasip1/debug/examples/det_vectors.wasm")
    $wasmPath = Join-Path $PSScriptRoot "org_xsd_det_vectors.wasm.txt"
    $wasm | Set-Content -Encoding utf8 $wasmPath
    if ((Get-Content $nativePath -Raw) -ne (Get-Content $wasmPath -Raw)) {
        throw "native/wasm deterministic math vectors differ"
    }
    Write-Host "[ORG-XSD] PASS: native and wasm deterministic math vectors are identical"
}
finally {
    Pop-Location
}