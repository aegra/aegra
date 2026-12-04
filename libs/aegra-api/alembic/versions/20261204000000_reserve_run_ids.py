"""Reserve execution identifiers independently of run and thread retention."""

import sqlalchemy as sa

from alembic import op

revision = "c8d1e4f6a290"
down_revision = "a3f7c1d9e2b4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("run_id_reservations", sa.Column("run_id", sa.Text(), primary_key=True))
    op.execute("LOCK TABLE runs IN SHARE ROW EXCLUSIVE MODE")
    op.execute("INSERT INTO run_id_reservations (run_id) SELECT run_id FROM runs")
    op.execute("""
        CREATE FUNCTION reserve_run_id() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            IF TG_OP = 'UPDATE' AND NEW.run_id IS NOT DISTINCT FROM OLD.run_id THEN
                RETURN NEW;
            END IF;
            EXECUTE format('INSERT INTO %I.run_id_reservations (run_id) VALUES ($1)', TG_TABLE_SCHEMA)
                USING NEW.run_id;
            RETURN NEW;
        END;
        $$
    """)
    op.execute("""
        CREATE TRIGGER reserve_run_id BEFORE INSERT OR UPDATE OF run_id ON runs
        FOR EACH ROW EXECUTE FUNCTION reserve_run_id()
    """)


def downgrade() -> None:
    op.execute("DROP TRIGGER reserve_run_id ON runs")
    op.execute("DROP FUNCTION reserve_run_id()")
    op.drop_table("run_id_reservations")
