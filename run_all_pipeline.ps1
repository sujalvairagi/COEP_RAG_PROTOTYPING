$ErrorActionPreference = "Stop"
$venvPython = "E:\RAG_PROTOTYPING\.venv\Scripts\python.exe"
$runner = Join-Path $PSScriptRoot "pipeline\run_full_pipeline.py"

if (-not (Test-Path -LiteralPath $venvPython)) {
    throw "Shared virtual-environment Python was not found: $venvPython"
}

# Dense embedding uses CUDA by default. "Run all" includes OCR and report stages.
# Additional arguments, such as --skip-crawl, are passed through to the Python runner.
& $venvPython -u $runner --with-ocr --include-reports @args
exit $LASTEXITCODE
