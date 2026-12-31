"""Load MuJoCo benchmark & 100-episode RL CSVs into MySQL and print SQL insights.

Usage:
  pip install pymysql python-dotenv
  python scripts/load_to_mysql.py
"""
import csv
import os
import pymysql
from dotenv import load_dotenv

load_dotenv()


def connect():
    return pymysql.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.getenv("MYSQL_USER", "amr_user"),
        password=os.getenv("MYSQL_PASSWORD", ""),
        database=os.getenv("MYSQL_DATABASE", "amr_lab"),
        charset="utf8mb4",
        autocommit=False,
    )


def load_rl_csv(cur, csv_path: str):
    cur.execute(
        "INSERT INTO runs (run_type, note) VALUES (%s, %s)",
        ("rl_domain_rand", "PPO AMR 100-episode OOD stress test"),
    )
    run_id = cur.lastrowid
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cur.executemany(
        """
        INSERT INTO rl_episodes
          (run_id, episode, friction, slope_deg, payload_kg, cargo_friction, steps, dist_m, reward, reason, success)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        [
            (
                run_id, int(r["episode"]), float(r["friction"]), float(r["slope_deg"]),
                float(r["payload_kg"]), float(r["cargo_friction"]), int(r["steps"]),
                float(r["dist_m"]), float(r["reward"]), r["reason"], int(r["success"]),
            )
            for r in rows
        ],
    )
    print(f"Loaded {len(rows)} rows -> rl_episodes (run_id={run_id})")
    return run_id


def load_bench_csv(cur, csv_path: str):
    if not os.path.exists(csv_path):
        return
    cur.execute(
        "INSERT INTO runs (run_type, note) VALUES (%s, %s)",
        ("amr_bench", "16-condition deterministic benchmark"),
    )
    run_id = cur.lastrowid
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cur.executemany(
        "INSERT INTO amr_benchmarks (run_id, param, value, distance_m, final_z_m) VALUES (%s, %s, %s, %s, %s)",
        [(run_id, r["param"], float(r["value"]), float(r["distance_m"]), float(r["final_z_m"])) for r in rows],
    )
    print(f"Loaded {len(rows)} rows -> amr_benchmarks (run_id={run_id})")


def print_sql_insights(cur, run_id: int):
    print("\n=== SQL Insight 1: Failure Breakdown (GROUP BY) ===")
    cur.execute(
        """
        SELECT reason, COUNT(*) AS cnt, ROUND(AVG(slope_deg), 2) AS avg_slope,
               ROUND(AVG(cargo_friction), 3) AS avg_cargo_fric
        FROM rl_episodes WHERE run_id = %s
        GROUP BY reason ORDER BY cnt DESC
        """,
        (run_id,),
    )
    for row in cur.fetchall():
        print(row)

    print("\n=== SQL Insight 2: Success Rate by Slope Bucket ===")
    cur.execute(
        """
        SELECT CONCAT(FLOOR(slope_deg / 5) * 5, '-', FLOOR(slope_deg / 5) * 5 + 5, ' deg') AS slope_band,
               COUNT(*) AS total, SUM(success) AS reached,
               ROUND(AVG(success) * 100, 1) AS success_pct
        FROM rl_episodes WHERE run_id = %s
        GROUP BY slope_band ORDER BY slope_band
        """,
        (run_id,),
    )
    for row in cur.fetchall():
        print(row)


def main():
    conn = connect()
    try:
        with conn.cursor() as cur:
            load_bench_csv(cur, "results/amr_benchmark.csv")
            rl_run_id = load_rl_csv(cur, "results/rl_domain_rand_100.csv")
            conn.commit()
            print_sql_insights(cur, rl_run_id)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
