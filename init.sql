\getenv replication_password REPLICATION_PASSWORD
SELECT format('CREATE ROLE replicator WITH REPLICATION LOGIN PASSWORD %L', :'replication_password') \gexec

-- These two column groups are the vertical fragments of the logical network_log.
CREATE TABLE network_log_identity (
    log_id bigint PRIMARY KEY,
    event_time timestamptz NOT NULL,
    source_ip inet NOT NULL,
    destination_ip inet NOT NULL
);

CREATE TABLE network_log_activity (
    log_id bigint PRIMARY KEY REFERENCES network_log_identity (log_id) ON DELETE CASCADE,
    category text NOT NULL CHECK (category IN ('normal', 'ddos', 'bruteforce', 'exploit')),
    protocol text NOT NULL,
    destination_port integer NOT NULL CHECK (destination_port BETWEEN 1 AND 65535),
    bytes_sent integer NOT NULL CHECK (bytes_sent >= 0),
    message text NOT NULL
);

-- Reassemble the vertical fragments into the single logical table.
CREATE VIEW network_log AS
SELECT
    identity.log_id,
    identity.event_time,
    identity.source_ip,
    identity.destination_ip,
    activity.category,
    activity.protocol,
    activity.destination_port,
    activity.bytes_sent,
    activity.message
FROM network_log_identity AS identity
JOIN network_log_activity AS activity USING (log_id);

-- Generate exactly 6,000 deterministic, synthetic records (1,500 per category).
INSERT INTO network_log_identity (log_id, event_time, source_ip, destination_ip)
SELECT
    i,
    TIMESTAMPTZ '2025-01-01 00:00:00+00' + i * INTERVAL '1 second',
    format('10.%s.%s.%s', (i / 65536) % 256, (i / 256) % 256, i % 256)::inet,
    format('192.168.%s.%s', (i / 256) % 256, i % 256)::inet
FROM generate_series(1, 6000) AS series(i);

INSERT INTO network_log_activity (log_id, category, protocol, destination_port, bytes_sent, message)
SELECT
    i,
    CASE i % 4
        WHEN 0 THEN 'normal'
        WHEN 1 THEN 'ddos'
        WHEN 2 THEN 'bruteforce'
        ELSE 'exploit'
    END,
    CASE WHEN i % 2 = 0 THEN 'TCP' ELSE 'UDP' END,
    CASE i % 4
        WHEN 0 THEN 443
        WHEN 1 THEN 80
        WHEN 2 THEN 22
        ELSE 8080
    END,
    (i * 37) % 65536,
    CASE i % 4
        WHEN 0 THEN 'Routine request recorded'
        WHEN 1 THEN 'High request rate flagged for review'
        WHEN 2 THEN 'Repeated authentication failures flagged'
        ELSE 'Suspicious request pattern flagged for review'
    END
FROM generate_series(1, 6000) AS series(i);
