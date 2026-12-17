import json
import subprocess
import sys


def test_admin_cli_provisions_scoped_key_and_revokes_it(tmp_path):
    database = tmp_path / "admin.db"

    def admin(*args, check=True):
        return subprocess.run(
            [sys.executable, "-m", "cardiovision.admin", "--db", str(database), *args],
            capture_output=True, text=True, check=check,
        )

    tenant = json.loads(admin("create-org", "Lab A").stdout)["organization_id"]
    app = json.loads(admin("create-app", tenant, "Client").stdout)["application_id"]
    issued = json.loads(admin("issue-key", app, "--scope", "usage:read").stdout)
    assert issued["api_key"].startswith("cv_")
    revoked = admin("revoke-key", issued["key_id"])
    assert json.loads(revoked.stdout) == {"revoked": True}
    assert issued["api_key"] not in revoked.stdout + revoked.stderr
    assert issued["api_key"].encode() not in database.read_bytes()
    assert admin("issue-key", app, "--scope", "unknown", check=False).returncode != 0
    assert admin("revoke-key", "unknown", check=False).returncode != 0
