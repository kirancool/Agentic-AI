# MySQL to PostgreSQL migration (Ergo + pgloader)

This package uses Amazon-FMR/Ergo through Hugging Face to review MySQL schema metadata and flag migration risks. `pgloader` performs the actual table creation, type conversion, index/foreign-key creation, and bulk data transfer. Ergo does not execute SQL and does not receive table rows.

## Prerequisites

- MySQL source database reachable from the machine running the migration.
- PostgreSQL destination database already created and empty. The script refuses to run if the `public` schema contains tables or views.
- Python 3.10+ and `pgloader` installed in the same Linux/WSL environment. On Windows, WSL2 is the recommended runtime because pgloader is designed for Linux; install pgloader inside WSL.
- Hugging Face token with access to an Inference Provider that serves `Amazon-FMR/Ergo`.

Install Python packages inside that environment:

```bash
python -m pip install mysql-connector-python psycopg2-binary python-dotenv huggingface_hub
```

## Configure

1. Copy `.env.mysql-postgresql` beside `mysql_to_postgresql_agent.py` and rename the copy to `.env.mysql-postgresql` if needed. The provided file already has that name.
2. Replace all `your_...` placeholders with credentials and database names.
3. Set `MYSQL_HOST` and `PG_HOST` to addresses reachable from WSL. If the databases run on Windows, `localhost` may not resolve to the Windows host from WSL; use the host IP/DNS reachable from WSL and ensure database firewall/listen settings allow it.
4. Ensure the PostgreSQL database exists and is empty. This script never drops or truncates existing objects.

## Run

From WSL, change to the directory containing these files (for example under `/mnt/e/Gen AI/Agentic AI Practice/MYSQLTOPSSQL`) and run:

```bash
python3 mysql_to_postgresql_agent.py
```

The script inventories tables and columns, asks Ergo for a metadata-only risk review, checks that the PostgreSQL target is empty, runs pgloader, then compares exact row counts table by table. The exact count pass can take substantial time for a 1 TB database. Set `VALIDATE_EXACT_COUNTS=false` to skip that expensive pass; use a separate validation plan before production cutover if you do.

Tune `PGLOADER_WORKERS` and `PGLOADER_CONCURRENCY` based on source, target, network, and server capacity. Start conservatively and benchmark on a representative subset before a full 1 TB transfer. Confirm adequate disk space, backups, maintenance window, and network stability.

## Output and recovery

- Console output includes the Ergo review and pgloader progress.
- `mysql_postgresql_migration.log` stores pgloader output.
- A pgloader failure can leave a partial load. Inspect the log and destination before retrying; the script intentionally refuses a non-empty target, so use a newly created empty destination after cleanup/recovery.

## Objects needing manual review

This flow migrates base tables and data. Review and recreate MySQL views, triggers, stored procedures/functions, events, users/grants, and application-specific behavior separately. MySQL identifiers are lowercased in PostgreSQL, so check for case collisions and quoted identifier dependencies. Review type conversions such as `TINYINT(1)` to boolean, zero dates to NULL, `DATETIME` to `TIMESTAMPTZ`, JSON to JSONB, unsigned integers, and enum/set columns before production use. Large-object/BLOB behavior and generated columns should also be checked against your schema and pgloader version.
