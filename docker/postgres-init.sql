-- Runs once, when the Postgres volume is first created.
-- SQLSage connects as this role: it can read, never write. This is a fourth safety
-- layer on top of SQLSage's own guard, read-only transactions and timeouts.
CREATE ROLE sqlsage_ro LOGIN PASSWORD 'sqlsage_ro';
ALTER ROLE sqlsage_ro SET default_transaction_read_only = on;
ALTER ROLE sqlsage_ro SET statement_timeout = '30s';
GRANT CONNECT ON DATABASE chinook TO sqlsage_ro;
GRANT USAGE ON SCHEMA public TO sqlsage_ro;
-- Tables created later by the owner (the seed step) are readable by the role.
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO sqlsage_ro;
