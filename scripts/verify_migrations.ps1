param(
    [string]$TestDatabaseName = "agent_learning_migration_test"
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot

Set-Location $ProjectRoot

$ExpectedDatabaseName = "agent_learning_migration_test"

if ($TestDatabaseName -ne $ExpectedDatabaseName) {
    throw (
        "安全检查失败：迁移验证脚本只允许操作 " +
        "$ExpectedDatabaseName，当前传入的是 $TestDatabaseName。"
    )
}

$DatabaseUrl = (
    "postgresql+psycopg://agent_user:" +
    "agent_dev_password_2026@127.0.0.1:55432/" +
    $TestDatabaseName
)

Write-Host ""
Write-Host "=== 1. 启动 PostgreSQL 容器 ==="

docker compose up -d postgres

Write-Host ""
Write-Host "=== 2. 重建迁移测试数据库 ==="

docker compose exec postgres `
    psql -U agent_user -d postgres `
    -c "DROP DATABASE IF EXISTS $TestDatabaseName WITH (FORCE);"

docker compose exec postgres `
    psql -U agent_user -d postgres `
    -c "CREATE DATABASE $TestDatabaseName;"

$env:DATABASE_URL = $DatabaseUrl

Write-Host ""
Write-Host "=== 3. 从空数据库升级到 Alembic head ==="

alembic upgrade head

Write-Host ""
Write-Host "=== 4. 检查当前 Revision 与 Head ==="

alembic current
alembic heads

Write-Host ""
Write-Host "=== 5. 检查 ORM 与数据库是否存在迁移漂移 ==="

alembic check

Write-Host ""
Write-Host "=== 6. 回滚一份迁移 ==="

alembic downgrade -1

Write-Host ""
Write-Host "=== 7. 再次升级到 Head ==="

alembic upgrade head

Write-Host ""
Write-Host "=== 8. 再次验证 ORM 与数据库一致 ==="

alembic check

Write-Host ""
Write-Host "=== 9. 显示测试数据库表 ==="

docker compose exec postgres `
    psql -U agent_user -d $TestDatabaseName `
    -c "\dt"

Write-Host ""
Write-Host "迁移验证成功：空库升级、回滚、重新升级、ORM 漂移检查均已完成。"