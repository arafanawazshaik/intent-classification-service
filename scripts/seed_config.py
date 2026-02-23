"""
Seed PostgreSQL with default routing rules and confidence thresholds.
Run after init_postgres.py to populate tables with initial data.
"""

import psycopg2
import os


def seed_data():
    """Insert default routing rules and thresholds."""
    conn = psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=int(os.environ.get("POSTGRES_PORT", 5432)),
        dbname=os.environ.get("POSTGRES_DB", "intent_config"),
        user=os.environ.get("POSTGRES_USER", "intent_service"),
        password=os.environ.get("POSTGRES_PASSWORD", "intent_pass_2019"),
    )
    conn.autocommit = True
    cur = conn.cursor()

    # Routing rules
    routing_rules = [
        ("billing_inquiry", "Billing Department", "billing_queue", 2),
        ("technical_support", "Technical Support - Level 1", "tech_support_l1", 2),
        ("plan_change", "Sales & Retention", "sales_queue", 3),
        ("cancellation", "Retention Team", "retention_queue", 1),
        ("new_service", "New Accounts", "new_accounts_queue", 3),
        ("network_issue", "Network Operations", "network_ops_queue", 1),
        ("device_support", "Device Support", "device_support_queue", 3),
        ("general_inquiry", "General Support", "general_queue", 4),
        ("complaint", "Customer Relations", "complaints_queue", 1),
    ]

    for intent, dept, queue, priority in routing_rules:
        cur.execute("""
            INSERT INTO intent_routing (intent_label, department, queue_name, priority)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (intent_label) DO UPDATE SET
                department = EXCLUDED.department,
                queue_name = EXCLUDED.queue_name,
                priority = EXCLUDED.priority,
                updated_at = CURRENT_TIMESTAMP;
        """, (intent, dept, queue, priority))

    print(f"Seeded {len(routing_rules)} routing rules")

    # Confidence thresholds
    thresholds = [
        ("billing_inquiry", 0.60),
        ("technical_support", 0.60),
        ("plan_change", 0.55),
        ("cancellation", 0.75),
        ("new_service", 0.55),
        ("network_issue", 0.60),
        ("device_support", 0.55),
        ("general_inquiry", 0.50),
        ("complaint", 0.70),
    ]

    for intent, threshold in thresholds:
        cur.execute("""
            INSERT INTO confidence_thresholds (intent_label, threshold)
            VALUES (%s, %s)
            ON CONFLICT (intent_label) DO UPDATE SET
                threshold = EXCLUDED.threshold,
                updated_at = CURRENT_TIMESTAMP;
        """, (intent, threshold))

    print(f"Seeded {len(thresholds)} confidence thresholds")

    # Service config
    configs = [
        ("model_type", "lstm", "Active model type"),
        ("shadow_mode", "false", "Shadow inference enabled"),
        ("cache_ttl", "3600", "Cache TTL in seconds"),
    ]

    for key, value, desc in configs:
        cur.execute("""
            INSERT INTO service_config (config_key, config_value, description)
            VALUES (%s, %s, %s)
            ON CONFLICT (config_key) DO UPDATE SET
                config_value = EXCLUDED.config_value,
                updated_at = CURRENT_TIMESTAMP;
        """, (key, value, desc))

    print(f"Seeded {len(configs)} service config entries")

    cur.close()
    conn.close()
    print("\nDatabase seeded successfully.")


if __name__ == "__main__":
    seed_data()