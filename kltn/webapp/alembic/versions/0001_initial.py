"""Tạo các bảng ban đầu."""

from alembic import op
import sqlalchemy as sa

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "runs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("owner_id", sa.String(36), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("attempts", sa.Integer, nullable=False),
        sa.Column("input_kind", sa.String(16), nullable=False),
        sa.Column("input_name", sa.String(120), nullable=False),
        sa.Column("input_sha256", sa.String(64)),
        sa.Column("sample_id", sa.String(64)),
        sa.Column("npy_angle", sa.Integer),
        sa.Column("patient_code", sa.String(16)),
        sa.Column("split_label", sa.String(16), nullable=False),
        sa.Column("error_code", sa.String(32)),
        sa.Column("error_message", sa.String(300)),
        sa.Column("created_at", sa.DateTime, nullable=False),
        sa.Column("started_at", sa.DateTime),
        sa.Column("finished_at", sa.DateTime),
        sa.Column("app_version", sa.String(40)),
    )
    op.create_index("ix_runs_owner_id", "runs", ["owner_id"])
    op.create_index("ix_runs_status", "runs", ["status"])
    op.create_index("ix_runs_created_at", "runs", ["created_at"])
    op.create_table(
        "run_results",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("run_id", sa.String(36), sa.ForeignKey("runs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("angle", sa.Integer, nullable=False),
        sa.Column("method", sa.String(32), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("psnr", sa.Float),
        sa.Column("ssim", sa.Float),
        sa.Column("rmse", sa.Float),
        sa.Column("seconds", sa.Float),
        sa.Column("device_name", sa.String(100)),
        sa.Column("checkpoint_sha256", sa.String(64)),
        sa.Column("error_message", sa.String(300)),
        sa.UniqueConstraint("run_id", "angle", "method"),
    )
    op.create_index("ix_run_results_run_id", "run_results", ["run_id"])
    op.create_table(
        "worker_state",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("ready", sa.Boolean, nullable=False),
        sa.Column("heartbeat_at", sa.DateTime),
        sa.Column("current_run_id", sa.String(36)),
        sa.Column("pid", sa.Integer),
        sa.Column("device", sa.String(100)),
    )
    op.create_table(
        "post_log",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("owner_id", sa.String(36), nullable=False),
        sa.Column("created_at", sa.DateTime, nullable=False),
    )
    op.create_index("ix_post_log_owner_time", "post_log", ["owner_id", "created_at"])


def downgrade() -> None:
    for table in ("post_log", "worker_state", "run_results", "runs"):
        op.drop_table(table)
