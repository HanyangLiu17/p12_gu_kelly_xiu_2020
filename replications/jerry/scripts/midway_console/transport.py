"""One verified SSH connection for commands and SFTP. Login prompts stay in the terminal."""

import base64
import getpass
import hashlib
import json
import shlex
import subprocess
import tempfile
import uuid
from pathlib import Path

import paramiko
from catalog import describe, manifest, sha


class TerminalLogin:
    def __init__(self, user):
        self.user = user

    def authenticate(self, transport):
        try:
            methods = transport.auth_none(self.user)
        except paramiko.BadAuthenticationType as exc:
            methods = exc.allowed_types

        def answer(title, instructions, prompts):
            if title or instructions:
                print(title, instructions, sep="\n", flush=True)
            return [
                (input if echo else getpass.getpass)(prompt) for prompt, echo in prompts
            ]

        attempted = set()
        while not transport.is_authenticated():
            if (
                "keyboard-interactive" in methods
                and "keyboard-interactive" not in attempted
            ):
                attempted.add("keyboard-interactive")
                methods = transport.auth_interactive(self.user, answer)
            elif "password" in methods and "password" not in attempted:
                attempted.add("password")
                methods = transport.auth_password(
                    self.user,
                    getpass.getpass("Midway CNetID password: "),
                    fallback=False,
                )
            elif "publickey" in methods and "publickey" not in attempted:
                attempted.add("publickey")
                agent = paramiko.Agent()
                try:
                    keys = agent.get_keys()
                    if not keys:
                        raise RuntimeError(
                            "The SSH server requires a key. Load your RCC key into ssh-agent."
                        )
                    for key in keys:
                        try:
                            methods = transport.auth_publickey(self.user, key)
                            break
                        except paramiko.AuthenticationException:
                            if key == keys[-1]:
                                raise
                finally:
                    agent.close()
            else:
                raise RuntimeError(
                    "SSH authentication is incomplete. Offered methods: "
                    + ", ".join(methods)
                )


class ConfirmNewHost(paramiko.MissingHostKeyPolicy):
    def missing_host_key(self, client, hostname, key):
        fingerprint = (
            base64.b64encode(hashlib.sha256(key.asbytes()).digest())
            .decode()
            .rstrip("=")
        )
        print(f"New SSH host {hostname} ({key.get_name()}) SHA256:{fingerprint}")
        if (
            input("Verify the host fingerprint and type yes to trust it: ")
            .strip()
            .lower()
            != "yes"
        ):
            raise RuntimeError("SSH host key was not accepted.")
        client.get_host_keys().add(hostname, key.get_name(), key)
        client.save_host_keys(str(Path.home() / ".ssh/gkx_console_known_hosts"))


DEPLOY = """
set -eu
umask 077
space=$1
commit=$2
bundle=$3
mkdir -p "$space/releases"
exec 9>"$space/deploy.lock"
flock 9
final="$space/releases/$commit"
if [ ! -d "$final" ]; then
    stage=$(mktemp -d "$space/releases/.install-XXXXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    git -C "$stage" init -q
    git -C "$stage" fetch -q "$bundle" HEAD
    [ "$(git -C "$stage" rev-parse FETCH_HEAD)" = "$commit" ]
    git -C "$stage" -c core.autocrlf=false checkout -q --detach "$commit"
    mv "$stage" "$final"
fi
test "$(git -C "$final" rev-parse HEAD)" = "$commit"
git -C "$final" diff --quiet HEAD --
test -z "$(git -C "$final" ls-files --others --exclude-standard)"
"""


class Connection:
    def __init__(self, cfg, repo):
        self.cfg, self.repo = cfg, repo
        self.client = paramiko.SSHClient()

    def open(self):
        known = Path.home() / ".ssh/gkx_console_known_hosts"
        known.parent.mkdir(mode=0o700, exist_ok=True)
        known.touch(mode=0o600, exist_ok=True)
        self.client.load_system_host_keys()
        self.client.load_host_keys(str(known))
        self.client.set_missing_host_key_policy(ConfirmNewHost())
        self.client.connect(
            self.cfg["host"],
            port=self.cfg["port"],
            username=self.cfg["user"],
            auth_strategy=TerminalLogin(self.cfg["user"]),
            timeout=25,
            banner_timeout=40,
            auth_timeout=150,
        )
        self.client.get_transport().set_keepalive(30)
        self.deploy()

    def execute(self, words, payload=None, timeout=90):
        stdin, stdout, stderr = self.client.exec_command(
            shlex.join([str(w) for w in words]), timeout=timeout
        )
        try:
            if payload is not None:
                stdin.write(json.dumps(payload, allow_nan=False) + "\n")
                stdin.flush()
            stdin.channel.shutdown_write()
            # Remote operations return a bounded JSON envelope. stderr is only diagnostic.
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=1) as pool:
                other = pool.submit(stderr.read)
                data = stdout.read().decode("utf-8", "replace")
                error = other.result().decode("utf-8", "replace")
            code = stdout.channel.recv_exit_status()
            return code, data, error
        finally:
            stdout.channel.close()

    def checked(self, words, **kw):
        rc, out, err = self.execute(words, **kw)
        if rc:
            raise RuntimeError(err.strip()[-1500:] or f"Remote command exited {rc}")
        return out.strip()

    def deploy(self):
        cfg = self.cfg
        self.checked(
            [
                "bash",
                "-c",
                'test -x "$1" || { echo "Missing remote interpreter: $1" >&2; exit 1; }; '
                'umask 077; mkdir -p "$2/incoming" "$2/releases"',
                "gkx",
                cfg["python"],
                cfg["space"],
            ]
        )
        self.checked(
            [
                cfg["python"],
                "-c",
                "import sys,filelock; assert sys.version_info >= (3,11), 'Use the project Python 3.12 environment'",
            ]
        )
        remote = cfg["space"] + "/incoming/" + uuid.uuid4().hex + ".bundle"
        release = cfg["space"] + "/releases/" + cfg["commit"]
        present = self.execute(["test", "-d", release])[0] == 0
        with self.client.open_sftp() as sftp:
            try:
                if not present:
                    with tempfile.TemporaryDirectory() as tmp:
                        bundle = Path(tmp) / "release.bundle"
                        subprocess.run(
                            [
                                "git",
                                "-C",
                                self.repo,
                                "bundle",
                                "create",
                                bundle,
                                "HEAD",
                            ],
                            check=True,
                        )
                        sftp.put(str(bundle), remote)
                self.checked(
                    ["bash", "-c", DEPLOY, "gkx", cfg["space"], cfg["commit"], remote],
                    timeout=180,
                )
            finally:
                if not present:
                    try:
                        sftp.remove(remote)
                    except FileNotFoundError:
                        pass
        self.remote_cli = release + "/replications/jerry/scripts/midway_console/remote.py"

    def rpc(self, action, params=None):
        rc, out, err = self.execute(
            [
                "bash",
                "-c",
                'if ! command -v squeue >/dev/null && [ -r /etc/profile ]; then . /etc/profile >&2; fi; exec "$@"',
                "gkx",
                self.cfg["python"],
                "-u",
                self.remote_cli,
            ],
            {"config": self.cfg, "action": action, "params": params or {}},
            timeout=240,
        )
        try:
            reply = json.loads(out.strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise RuntimeError(
                err.strip()[-1000:]
                or "SSH returned no valid response. Reconnect from the launcher."
            )
        if rc or "error" in reply:
            raise RuntimeError(reply.get("error", "Remote operation failed"))
        return reply["value"]

    def upload(self, folder, update):
        info = describe(folder)
        if any(x["id"] == info["id"] for x in self.rpc("overview")["sources"]):
            return "Already available on Midway"
        names = manifest(folder / "manifest.json")["sha256"]
        sizes = {n: (folder / n).stat().st_size for n in names}
        upload = uuid.uuid4().hex
        stage = f"{self.cfg['space']}/incoming/{upload}"
        total, sent = sum(sizes.values()), 0
        with self.client.open_sftp() as ftp:
            ftp.mkdir(stage, mode=0o700)
            try:
                for n, expected in names.items():
                    if sha(folder / n) != expected:
                        raise ValueError(f"Local digest mismatch: {n}")
                    ftp.put(
                        str(folder / n),
                        f"{stage}/{n}",
                        callback=lambda now, _: update(n, sent + now, total),
                    )
                    sent += sizes[n]
                if sha(folder / "manifest.json") != info["id"]:
                    raise ValueError("Local snapshot changed during upload.")
                ftp.put(str(folder / "manifest.json"), stage + "/manifest.json")
                return self.rpc(
                    "finish_import",
                    {"id": info["id"], "upload": upload, "sizes": sizes},
                )
            finally:
                try:
                    for n in ftp.listdir(stage):
                        ftp.remove(stage + "/" + n)
                    ftp.rmdir(stage)
                except FileNotFoundError:
                    pass

    def download(self, ident, parent, update):
        src = self.rpc("source", {"id": ident})
        target = parent / ident
        if target.exists():
            if describe(target)["id"] != ident or any(
                sha(target / n) != h
                for n, h in manifest(target / "manifest.json")["sha256"].items()
            ):
                raise ValueError(
                    "Local destination contains a different or damaged snapshot."
                )
            return str(target)
        parent.mkdir(parents=True, exist_ok=True)
        with (
            self.client.open_sftp() as ftp,
            tempfile.TemporaryDirectory(dir=parent) as tmp,
        ):
            stage = Path(tmp) / "snapshot"
            stage.mkdir()
            remote = src["path"]
            ftp.get(remote + "/manifest.json", str(stage / "manifest.json"))
            if sha(stage / "manifest.json") != ident:
                raise ValueError("Remote snapshot changed before download.")
            names = manifest(stage / "manifest.json")["sha256"]
            total = sum(ftp.stat(remote + "/" + n).st_size for n in names)
            sent = 0
            for n, expected in names.items():
                ftp.get(
                    remote + "/" + n,
                    str(stage / n),
                    callback=lambda now, _: update(n, sent + now, total),
                )
                if sha(stage / n) != expected:
                    raise ValueError(f"Downloaded digest mismatch: {n}")
                sent += (stage / n).stat().st_size
            stage.rename(target)
        return str(target)

    def results(self, ident, parent, update):
        detail = self.rpc("detail", {"id": ident})
        if not detail["result"]:
            raise ValueError("The trial has no published result yet.")
        remote = detail["result"]["path"]
        parent = parent / "console_results"
        parent.mkdir(parents=True, exist_ok=True)
        dest = parent / ident
        names = ("fit.json", "predictions.csv", "importance.csv")
        with (
            self.client.open_sftp() as ftp,
            tempfile.TemporaryDirectory(dir=parent) as tmp,
        ):
            stage = Path(tmp) / "result"
            stage.mkdir()
            sizes = {n: ftp.stat(remote + "/" + n).st_size for n in names}
            total, sent = sum(sizes.values()), 0
            for n in names:
                ftp.get(
                    remote + "/" + n,
                    str(stage / n),
                    callback=lambda now, _: update(n, sent + now, total),
                )
                sent += sizes[n]
            meta = {
                "id": ident,
                "result": detail["result"],
                "sha256": {n: sha(stage / n) for n in names},
            }
            (stage / "receipt.json").write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )
            if dest.exists():
                if any(
                    not (dest / n).is_file() or sha(dest / n) != h
                    for n, h in meta["sha256"].items()
                ):
                    raise ValueError(
                        "Choose a new local destination for this changed result."
                    )
            else:
                stage.rename(dest)
        return str(dest)

    def close(self):
        self.client.close()
