"""Database management for ViTPoultry inspection records."""

import os
import sqlite3
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "poultry_health.db")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            farm_block TEXT DEFAULT 'Kandang Utama (Flock A)',
            sample_source TEXT DEFAULT 'Unggahan Langsung',
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            diagnosis TEXT NOT NULL,
            severity TEXT NOT NULL,
            symptom TEXT,
            recommendations TEXT,
            image_filename TEXT,
            notes TEXT
        )
    """)
    conn.commit()

    # Pre-populate with realistic sample history if empty
    cursor.execute("SELECT COUNT(*) as count FROM inspections")
    if cursor.fetchone()["count"] == 0:
        sample_records = [
            (
                "2026-11-09 08:30:00",
                "Kandang Broiler 1",
                "sample_healthy_1.jpg",
                "Healthy (Sehat)",
                81.6,
                "Feses Unggas Normal / Sehat (Healthy)",
                "Normal",
                "Feses bertekstur padat dengan tudung asam urat putih normal.",
                "Kondisi pencernaan optimal. Pertahankan manajemen sekam kering.",
                "sample_healthy_1.jpg",
                "Pemeriksaan rutin pagi hari. Kondisi ayam aktif."
            ),
            (
                "2026-11-09 10:15:00",
                "Kandang Layer B",
                "sample_unhealthy_coccidiosis.jpg",
                "Unhealthy (Terinfeksi)",
                79.8,
                "Suspek Koksidiosis (Coccidiosis / Eimeria sp.)",
                "Kritis",
                "Terdeteksi bercak lendir hemoragik (darah) dan konsistensi tinja cair.",
                "Isolasi ayam. Berikan antikoksidia Toltrazuril dan ganti sekam lembap.",
                "sample_unhealthy_coccidiosis.jpg",
                "Ditemukan 3 ekor ayam lesu di sudut barat kandang."
            ),
            (
                "2026-11-09 14:00:00",
                "Kandang Petelur C",
                "sample_healthy_2.jpg",
                "Healthy (Sehat)",
                76.2,
                "Feses Unggas Normal / Sehat (Healthy)",
                "Normal",
                "Bentuk silindris padat khas feses usus sehat.",
                "Jaga kebersihan alas sekam dan protokol biosekuriti.",
                "sample_healthy_2.jpg",
                "Pemeriksaan siang pasca pemberian pakan."
            ),
            (
                "2026-11-09 16:45:00",
                "Kandang Karantina",
                "sample_unhealthy_salmonella.jpg",
                "Unhealthy (Terinfeksi)",
                77.1,
                "Suspek Salmonellosis / Enteritis Bakterial",
                "Tinggi",
                "Tinja encer berwarna kekuningan kehijauan.",
                "Perketat biosekuriti kandang dan berikan antibiotik spektrum luas.",
                "sample_unhealthy_salmonella.jpg",
                "Ayam baru datang dari peternakan mitra, dalam karantina."
            )
        ]
        cursor.executemany("""
            INSERT INTO inspections (
                timestamp, farm_block, sample_source, prediction, confidence,
                diagnosis, severity, symptom, recommendations, image_filename, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, sample_records)
        conn.commit()

    conn.close()


def add_inspection(record: dict) -> int:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO inspections (
            timestamp, farm_block, sample_source, prediction, confidence,
            diagnosis, severity, symptom, recommendations, image_filename, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        record.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        record.get("farm_block", "Kandang Utama"),
        record.get("sample_source", "Unggahan"),
        record.get("prediction", "Unknown"),
        record.get("confidence", 0.0),
        record.get("diagnosis", "Tidak diketahui"),
        record.get("severity", "Sedang"),
        record.get("symptom", ""),
        record.get("recommendations", ""),
        record.get("image_filename", ""),
        record.get("notes", "")
    ))
    record_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return record_id


def get_inspections(limit: int = 50) -> list:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM inspections ORDER BY id DESC LIMIT ?", (limit,))
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def get_statistics() -> dict:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) as total FROM inspections")
    total = cursor.fetchone()["total"]

    cursor.execute("SELECT COUNT(*) as healthy FROM inspections WHERE prediction LIKE 'Healthy%'")
    healthy = cursor.fetchone()["healthy"]

    unhealthy = total - healthy
    health_rate = round((healthy / total * 100), 1) if total > 0 else 100.0

    cursor.execute("""
        SELECT diagnosis, COUNT(*) as count 
        FROM inspections 
        GROUP BY diagnosis 
        ORDER BY count DESC
    """)
    diagnosis_breakdown = [dict(r) for r in cursor.fetchall()]

    conn.close()
    return {
        "total_inspections": total,
        "healthy_count": healthy,
        "unhealthy_count": unhealthy,
        "health_rate_pct": health_rate,
        "diagnosis_breakdown": diagnosis_breakdown
    }


def delete_inspection(record_id: int) -> bool:
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM inspections WHERE id = ?", (record_id,))
    deleted = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


if __name__ == "__main__":
    init_db()
    print("Database initialized successfully at", DB_PATH)
