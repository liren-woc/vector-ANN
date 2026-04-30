$ErrorActionPreference = "Stop"

$env:PATH = "D:\vector_ann_lab_conda_pg\Library\bin;$env:PATH"
$dataDir = "D:\vector_ann_lab_pgdata"

if (-not (Test-Path $dataDir)) {
    throw "Data directory not found: $dataDir"
}

pg_ctl -D $dataDir stop
Write-Output "PostgreSQL stopped."
