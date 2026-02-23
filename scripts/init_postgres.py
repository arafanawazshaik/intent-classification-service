"""
Initialize PostgreSQL Schema.
Creates tables for routing rules, confidence thresholds, and service config.
Run once after PostgreSQL container is started.
"""

import psycopg2
import os


def init_database():
    """Create all required tables."""
    conn = psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=int(os.environ.get("POSTGRES_PORT", 5432)),
        dbname=os.environ.get("POSTGRES_DB", "intent_config"),
        user=os.environ.get("POSTGRES_USER", "intent_service"),
        password=os.environ.get("POSTGRES_PASSWORD", "intent_pass_2019"),
    )
    conn.autocommit = True
    cur = conn.cursor()

    # Table 1: Intent routing rules
    cur.execute("""
        CREATE TABLE IF NOT EXISTS intent_routing (
            id SERIAL PRIMARY KEY,
            intent_label VARCHAR(50) UNIQUE NOT NULL,
            department VARCHAR(100) NOT NULL,
            queue_name VARCHAR(50) NOT NULL,
            priority INTEGER DEFAULT 3,
            is_active BOOLEAN DEFAULT TRUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    print("Created table: intent_routing")

    # Table 2: Confidence thresholds per intent
    cur.execute("""
        CREATE TABLE IF NOT EXISTS confidence_thresholds (
            id SERIAL PRIMARY KEY,
            intent_label VARCHAR(50) UNIQUE NOT NULL,
            threshold DECIMAL(4,3) NOT NULL DEFAULT 0.650,
            is_active BOOLEAN DEFAULT TRUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    print("Created table: confidence_thresholds")

    # Table 3: Service configuration key-value store
    cur.execute("""
        CREATE TABLE IF NOT EXISTS service_config (
            id SERIAL PRIMARY KEY,
            config_key VARCHAR(100) UNIQUE NOT NULL,
            config_value TEXT NOT NULL,
            description VARCHAR(255),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    print("Created table: service_config")

    cur.close()
    conn.close()
    print("\nPostgreSQL schema initialized successfully.")


if __name__ == "__main__":
    init_database()