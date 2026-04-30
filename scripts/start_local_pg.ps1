$ErrorActionPreference = "Stop"

$env:PATH = "D:\vector_ann_lab_conda_pg\Library\bin;$env:PATH"
$dataDir = "D:\vector_ann_lab_pgdata"
$logFile = Join-Path $dataDir "server.log"

if (-not (Test-Path $dataDir)) {
    throw "Data directory not found: $dataDir"
}

pg_ctl -D $dataDir -l $logFile -o "-p 5433" start
Write-Output "PostgreSQL started on localhost:5433"
