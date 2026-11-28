#!/bin/sh
# Create tables and load the demo data on first start (no-op when data exists).
set -e
python -m app.db.seed
exec "$@"
