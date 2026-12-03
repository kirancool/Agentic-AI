"""AI-reviewed MySQL -> PostgreSQL migration wrapper for large databases.

Hugging Face's Amazon-FMR/Ergo reviews source schema metadata only. pgloader performs
schema conversion and COPY-based bulk transfer; this script validates row counts.
Run from Linux/WSL where pgloader is installed and can reach both database servers.
"""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import quote

import mysql.connector
import psycopg2
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from psycopg2 import sql as pgsql

load_dotenv(Path(__file__).resolve().with_name(".env.mysql-postgresql"))

REQUIRED = [
    "MYSQL_USER", "MYSQL_PASSWORD", "MYSQL_DATABASE",
    "PG_USER", "PG_PASSWORD", "PG_DATABASE", "HF_TOKEN",
]
missing = [name for name in REQUIRED if not os.getenv(name)]
if missing:
    raise EnvironmentError("Missing values in .env.mysql-postgresql: " + ", ".join(missing))

MYSQL_CFG = {
    "host": os.getenv("MYSQL_HOST", "localhost"),
    "port": int(os.getenv("MYSQL_PORT", "3306")),
    "user": os.environ["MYSQL_USER"],
    "password": os.environ["MYSQL_PASSWORD"],
    "database": os.environ["MYSQL_DATABASE"],
}
PG_CFG = {
    "host": os.getenv("PG_HOST", "localhost"),
    "port": int(os.getenv("PG_PORT", "5432")),
    "user": os.environ["PG_USER"],
    "password": os.environ["PG_PASSWORD"],
    "dbname": os.environ["PG_DATABASE"],
}
HF_MODEL = os.getenv("HF_MODEL_ID", "Amazon-FMR/Ergo")
HF_PROVIDER = os.getenv("HF_PROVIDER", "auto")
PGLOADER_BIN = os.getenv("PGLOADER_BIN", "pgloader")
PGLOADER_WORKERS = int(os.getenv("PGLOADER_WORKERS", "8"))
PGLOADER_CONCURRENCY = int(os.getenv("PGLOADER_CONCURRENCY", "4"))
RUN_EXACT_COUNT_VALIDATION = os.getenv("VALIDATE_EXACT_COUNTS", "true").lower() == "true"
LOG_PATH = Path(os.getenv("MIGRATION_LOG", "mysql_postgresql_migration.log"))
if not LOG_PATH.is_absolute():
    LOG_PATH = Path(__file__).resolve().parent / LOG_PATH


def mysql_connect():
    return mysql.connector.connect(**MYSQL_CFG)


def pg_connect():
    return psycopg2.connect(**PG_CFG)


def mysql_quote(identifier: str) -> str:
    return "`" + identifier.replace("`", "``") + "`"


def inspect_source():
    conn = mysql_connect()
    cur = conn.cursor(dictionary=True)
    db = MYSQL_CFG["database"]
    try:
        cur.execute("""SELECT TABLE_NAME,TABLE_TYPE,ENGINE,TABLE_ROWS,DATA_LENGTH,INDEX_LENGTH
                       FROM information_schema.TABLES WHERE TABLE_SCHEMA=%s
                       ORDER BY TABLE_TYPE,TABLE_NAME""", (db,))
        tables = cur.fetchall()
        cur.execute("""SELECT TABLE_NAME,COLUMN_NAME,ORDINAL_POSITION,COLUMN_TYPE,
                    IS_NULLABLE,COLUMN_DEFAULT,EXTRA,CHARACTER_SET_NAME,COLLATION_NAME
                    FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=%s
                    ORDER BY TABLE_NAME,ORDINAL_POSITION""", (db,))
        columns = cur.fetchall()
        cur.execute("SELECT COUNT(*) FROM information_schema.VIEWS WHERE TABLE_SCHEMA=%s", (db,))
        views = cur.fetchone()["COUNT(*)"]
        cur.execute("SELECT COUNT(*) FROM information_schema.TRIGGERS WHERE TRIGGER_SCHEMA=%s", (db,))
        triggers = cur.fetchone()["COUNT(*)"]
        cur.execute("SELECT COUNT(*) FROM information_schema.ROUTINES WHERE ROUTINE_SCHEMA=%s", (db,))
        routines = cur.fetchone()["COUNT(*)"]
        estimates = {
            row["TABLE_NAME"]: {
                "estimated_rows": int(row["TABLE_ROWS"] or 0),
                "data_bytes": int(row["DATA_LENGTH"] or 0),
                "index_bytes": int(row["INDEX_LENGTH"] or 0),
            }
            for row in tables if row["TABLE_TYPE"] == "BASE TABLE"
        }
        report = {
            "database": db,
            "tables": tables,
            "columns": columns,
            "estimated_table_sizes": estimates,
            "view_count": views,
            "trigger_count": triggers,
            "routine_count": routines,
        }
        return report
    finally:
        cur.close()
        conn.close()


def ergo_schema_review(report):
    client = InferenceClient(
        model=HF_MODEL,
        provider=HF_PROVIDER,
        api_key=os.environ["HF_TOKEN"],
        timeout=300,
    )
    # Schema metadata only. No rows or column values are sent to Hugging Face.
    schema_summary = {
        "database": report["database"],
        "tables": [
            {"name": t["TABLE_NAME"], "kind": t["TABLE_TYPE"],
             "estimated_rows": t["TABLE_ROWS"],
             "data_bytes": t["DATA_LENGTH"], "index_bytes": t["INDEX_LENGTH"]}
            for t in report["tables"]
        ],
        "columns": [
            {"table": c["TABLE_NAME"], "name": c["COLUMN_NAME"],
             "mysql_type": c["COLUMN_TYPE"], "nullable": c["IS_NULLABLE"],
             "extra": c["EXTRA"]}
            for c in report["columns"]
        ],
        "views": report["view_count"],
        "triggers": report["trigger_count"],
        "routines": report["routine_count"],
    }
    result = client.chat_completion(
        messages=[
            {"role": "system", "content": (
                "You are a database migration planning agent. Review this MySQL schema "
                "inventory for a MySQL-to-PostgreSQL bulk migration. Identify risky types, "
                "objects pgloader may not migrate, case/identifier issues, and checks the "
                "operator should perform. Do not invent data values or claim migration is done. "
                "Return concise actionable findings."
            )},
            {"role": "user", "content": json.dumps(schema_summary, default=str)},
        ],
        max_tokens=1200,
        temperature=0.1,
    )
    return result.choices[0].message.content


def ensure_empty_postgres_target():
    conn = pg_connect()
    cur = conn.cursor()
    try:
        cur.execute("""SELECT COUNT(*) FROM information_schema.tables
                    WHERE table_schema='public' AND table_type IN ('BASE TABLE','VIEW')""")
        count = cur.fetchone()[0]
        if count:
            raise RuntimeError(
                f"Target database {PG_CFG['dbname']} already has {count} public tables/views. "
                "Use a new empty PostgreSQL database; this migration deliberately does not drop or truncate target objects."
            )
    finally:
        cur.close()
        conn.close()


def connection_uri(user, password, host, port, database, scheme):
    return (
        f"{scheme}://{quote(user, safe='')}:{quote(password, safe='')}@"
        f"{host}:{port}/{quote(database, safe='')}"
    )


def make_pgloader_command_file():
    mysql_uri = connection_uri(
        MYSQL_CFG["user"], MYSQL_CFG["password"], MYSQL_CFG["host"],
        MYSQL_CFG["port"], MYSQL_CFG["database"], "mysql",
    )
    pg_uri = connection_uri(
        PG_CFG["user"], PG_CFG["password"], PG_CFG["host"],
        PG_CFG["port"], PG_CFG["dbname"], "postgresql",
    )
    return f"""LOAD DATABASE
     FROM {mysql_uri}
     INTO {pg_uri}

 WITH include no drop, create tables, no truncate, create indexes,
      reset sequences, foreign keys, downcase identifiers,
      workers = {PGLOADER_WORKERS}, concurrency = {PGLOADER_CONCURRENCY}

 SET PostgreSQL PARAMETERS
     maintenance_work_mem to '1GB',
     work_mem to '64MB',
     search_path to 'public'

 SET MySQL PARAMETERS
     net_read_timeout = '120',
     net_write_timeout = '120'

 CAST type datetime to timestamptz drop default drop not null using zero-dates-to-null,
      type timestamp to timestamptz drop default drop not null using zero-dates-to-null,
      type date to date drop default drop not null using zero-dates-to-null,
      type tinyint when (= 1 precision) to boolean using tinyint-to-boolean,
      type json to jsonb;
"""


def run_pgloader():
    exe = shutil.which(PGLOADER_BIN)
    if not exe:
        raise EnvironmentError(
            f"'{PGLOADER_BIN}' was not found. Install pgloader and run this script in the same Linux/WSL environment."
        )
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mysql_pg_migration_") as tmpdir:
        load_file = Path(tmpdir) / "migration.load"
        load_file.write_text(make_pgloader_command_file(), encoding="utf-8")
        print(f"Running pgloader. Log: {LOG_PATH}")
        with LOG_PATH.open("w", encoding="utf-8") as log, subprocess.Popen(
            [exe, str(load_file)], stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                safe = line.replace(MYSQL_CFG["password"], "***").replace(PG_CFG["password"], "***")
                log.write(safe)
                log.flush()
                print(safe, end="")
            return_code = proc.wait()
    if return_code:
        raise RuntimeError(
            f"pgloader exited with status {return_code}. Review {LOG_PATH}; the target may contain a partial load. "
            "Do not rerun until you have inspected the destination and log."
        )


def validate_exact_counts(source_tables):
    mysql = mysql_connect()
    mcur = mysql.cursor()
    pg = pg_connect()
    pcur = pg.cursor()
    report = []
    try:
        for table_name in source_tables:
            mcur.execute(f"SELECT COUNT(*) FROM {mysql_quote(table_name)}")
            source_count = int(mcur.fetchone()[0])
            target_name = table_name.lower()
            pcur.execute(pgsql.SQL("SELECT COUNT(*) FROM public.{}").format(pgsql.Identifier(target_name)))
            target_count = int(pcur.fetchone()[0])
            report.append({"table": table_name, "mysql_rows": source_count,
                           "postgres_rows": target_count, "match": source_count == target_count})
            print(f"Validate {table_name}: MySQL={source_count:,}; PostgreSQL={target_count:,}")
        return report
    finally:
        mcur.close(); mysql.close(); pcur.close(); pg.close()


def main():
    print("Inspecting MySQL schema metadata...")
    report = inspect_source()
    print("\n=== HUGGING FACE ERGO SCHEMA REVIEW ===\n")
    print(ergo_schema_review(report))

    ensure_empty_postgres_target()
    print("\nPostgreSQL target is empty. Starting schema and data migration...")
    run_pgloader()

    if RUN_EXACT_COUNT_VALIDATION:
        source_tables = [
            row["TABLE_NAME"] for row in report["tables"]
            if row["TABLE_TYPE"] == "BASE TABLE"
        ]
        validation = validate_exact_counts(source_tables)
        mismatches = [r for r in validation if not r["match"]]
        if mismatches:
            print("\nRow-count mismatches:")
            print(json.dumps(mismatches, indent=2))
            raise SystemExit("Migration completed but validation found mismatches.")
        print("\nAll table row counts match.")
    else:
        print("Exact row-count validation disabled by VALIDATE_EXACT_COUNTS=false.")

    print(f"\nMigration completed. Pgloader log: {LOG_PATH}")
    print("Review the Ergo findings for views, triggers, routines, and application-level semantics.")


if __name__ == "__main__":
    main()
