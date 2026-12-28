#!/usr/bin/env python3
"""Checks what a person sees when they type the install in a terminal (specs/0187).

    test-install-terminal.py <anet-<n>-linux-x86_64.tar.gz>

Starts real shells in pseudo-terminals, types into them and reads what comes
back. Run it as root on a throwaway Ubuntu, such as a container: it makes an
account for each case, starts an SSH server and lets root sign in to those
accounts. It needs bash, zsh, fish, tmux, sudo, openssh-server and the right to
mount (docker run --cap-add SYS_ADMIN --security-opt apparmor=unconfined).
The archive's .sha256 must lie beside it.
"""

import concurrent.futures
import fcntl
import os
import pathlib
import pwd
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
INSTALL_SECONDS = 300
ANSWER_SECONDS = 60
START_UP_LINES = {
    "bash": 'case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) export PATH="$HOME/.local/bin:$PATH" ;; esac',
    "fish": 'contains -- "$HOME/.local/bin" $PATH; or set -gx PATH "$HOME/.local/bin" $PATH',
}
START_UP_LINES["zsh"] = START_UP_LINES["bash"]
PATH_LINES = {"bash": 'export PATH="$HOME/.local/bin:$PATH"', "fish": START_UP_LINES["fish"]}
PATH_LINES["zsh"] = PATH_LINES["bash"]
START_UP_FILES = {"bash": ".bashrc", "zsh": ".zshrc", "fish": ".config/fish/conf.d/anet.fish"}

ADDED = "install.sh: added one line to "
NEW_SHELL = "install.sh: this is now a new shell"
PATH_HINT = "install.sh: to use anet in this terminal, run: "
INSTALLED = "is installed for this account"


class Release:
    """A signed copy of the archive and an installer that pins its keys."""

    def __init__(self, source_archive, folder):
        self.folder = folder
        self.archive = folder / source_archive.name
        shutil.copy(source_archive, self.archive)
        shutil.copy(f"{source_archive}.sha256", f"{self.archive}.sha256")
        name = source_archive.name.removesuffix(".tar.gz")
        self.number = name.split("-")[1]
        key = folder / "installer-key"
        run("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "", "-f", key)
        run("ssh-keygen", "-q", "-Y", "sign", "-f", key, "-n", "anet-release", self.archive)
        run("tar", "-C", folder, "-xzf", self.archive)
        printed = run(folder / name / "anet", "version")
        release_key = re.search(r"^release key (.+)$", printed, re.MULTILINE).group(1)
        installer_key = " ".join(key.with_suffix(".pub").read_text().split()[:2])
        self.installer = folder / "install.sh"
        run(HERE / "stamp-install.sh", HERE / "install.sh", release_key, installer_key, self.installer)
        self.changed_archive = folder / "changed" / self.archive.name
        self.changed_archive.parent.mkdir()
        shutil.copy(self.archive, self.changed_archive)
        for suffix in (".sha256", ".sig"):
            shutil.copy(f"{self.archive}{suffix}", f"{self.changed_archive}{suffix}")
        with self.changed_archive.open("ab") as changed:
            changed.write(b"x")
        run("chmod", "-R", "a+rX", folder)
        key.chmod(0o600)
        self.as_file = f"bash {self.installer} --archive {self.archive}"
        self.piped = f"cat {self.installer} | bash -s -- --archive {self.archive}"


def run(*command):
    result = subprocess.run([str(part) for part in command], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{command} ended with {result.returncode}: {result.stdout}{result.stderr}")
    return result.stdout


def check(holds, what):
    if not holds:
        raise AssertionError(what)


class Account:
    """A fresh account, as `useradd` makes one from the system's own files."""

    def __init__(self, name, shell):
        self.name = name
        self.shell = shell
        run("useradd", "--create-home", "--shell", shutil.which(shell), name)
        self.home = pathlib.Path(pwd.getpwnam(name).pw_dir)
        self.uid = pwd.getpwnam(name).pw_uid
        if shell == "zsh":
            # Without one, zsh opens its own set-up questions first.
            self.write(".zshrc", "# kept\n")

    def write(self, relative_path, text):
        path = self.home / relative_path
        path.write_text(text)
        os.chown(path, self.uid, self.uid)

    def start_up_lines(self, relative_path=None):
        path = self.home / (relative_path or START_UP_FILES[self.shell])
        if not path.exists():
            return 0
        return path.read_text().splitlines().count(START_UP_LINES[self.shell])

    def files_in_home(self):
        # An emulated x86-64 machine keeps a cache of its own in .cache.
        return {path.name for path in self.home.iterdir()} - {".cache"}

    def files_outside_home(self):
        found = run("find", "/", "-xdev", "(", "-path", "/proc", "-o", "-path", "/dev", "-o", "-path", self.home, ")",
                    "-prune", "-o", "-user", self.name, "-print")
        return set(found.split())


class Window:
    """A terminal window with a shell in it."""

    def __init__(self, account=None, environment=None):
        self.shell = account.shell if account else "bash"
        self.output = ""
        self.asked = 0
        entry = pwd.getpwnam(account.name if account else "root")
        master, slave = os.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 60, 1000, 0, 0))
        os.fchown(slave, entry.pw_uid, -1)
        self.process = subprocess.Popen(
            ["setsid", "--ctty", entry.pw_shell, "-i"],
            stdin=slave, stdout=slave, stderr=slave, cwd=entry.pw_dir,
            user=entry.pw_uid, group=entry.pw_gid, extra_groups=[], umask=0o022,
            env={"HOME": entry.pw_dir, "USER": entry.pw_name, "LOGNAME": entry.pw_name, "SHELL": entry.pw_shell,
                 "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "TERM": "xterm",
                 "LANG": "C.UTF-8", **(environment or {})},
        )
        os.close(slave)
        self.master = master
        threading.Thread(target=self.read, daemon=True).start()
        self.pid()

    def read(self):
        while True:
            try:
                self.output += os.read(self.master, 65536).decode(errors="replace")
            except OSError:
                return

    def type(self, line):
        os.write(self.master, line.encode() + b"\r")

    def wait_for(self, pattern, seconds, since=0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            found = re.search(pattern, self.output[since:])
            if found:
                return found
            time.sleep(0.05)
        return None

    def ask(self, command):
        """What `command` prints. Typed again while a shell that is still
        starting has thrown the first line away."""
        self.asked += 1
        since = len(self.output)
        for _ in range(ANSWER_SECONDS // 5):
            self.type(f'echo "A{self.asked}<$({command})>"')
            found = self.wait_for(rf"A{self.asked}<([^$>]*)>", 5, since)
            if found:
                return found.group(1).strip()
        raise AssertionError(f"no answer to `{command}` in:\n{self.output}")

    def pid(self):
        return self.ask("echo $fish_pid" if self.shell == "fish" else "echo $$")

    def install(self, command, ends_with=INSTALLED):
        """Types an install, waits for its last message and gives what it said."""
        since = len(self.output)
        self.type(command)
        check(self.wait_for(ends_with, INSTALL_SECONDS, since), f"the install did not end:\n{self.output}")
        return self.output[since:]

    def finds_anet(self, release):
        return self.ask("anet version 2>&1 | grep '^release [0-9]'").startswith(f"release {release.number} ")


def in_order(text, *parts):
    places = [text.find(part) for part in parts]
    return -1 not in places and places == sorted(places)


def typed_first_install(release, account):
    window = Window(account)
    folder = account.home / "a folder"
    window.type(f"mkdir '{folder}'; cd '{folder}'; umask 077")
    window.type("set -gx release mine; set -gx work mine" if account.shell == "fish" else "export release=mine work=mine")
    terminal = window.ask("tty")
    first_shell = window.pid()
    outside_before = account.files_outside_home()
    said = window.install(release.piped)
    start_up_file = account.home / START_UP_FILES[account.shell]
    check(window.pid() != first_shell, "no new shell opened")
    check(in_order(said, f"{ADDED}{start_up_file}", NEW_SHELL, INSTALLED), f"the messages are not as written:\n{said}")
    check(PATH_HINT not in said, "a line to type was printed beside the new shell")
    check(window.finds_anet(release), "anet is not found in the window that installed it")
    check(window.ask("umask").endswith("077"), "the new shell has another umask")
    check(window.ask("echo $release $work") == "mine mine", "the new shell has the script's variables")
    check(window.ask("tty") == terminal, "the new shell names another terminal")
    check(window.ask("pwd") == str(folder), "the new shell is in another folder")
    left_outside = account.files_outside_home() - outside_before
    check(not left_outside, f"files are left outside the home folder: {left_outside}")

    second_shell = window.pid()
    said = window.install(release.piped)
    check(window.pid() == second_shell, "the second install opened a shell")
    check(ADDED not in said and PATH_HINT not in said, "the second install still explains how anet is found")

    next_window = Window(account)
    check(next_window.finds_anet(release), "anet is not found in a new window")
    next_shell = next_window.pid()
    next_window.install(release.as_file)
    check(next_window.pid() == next_shell, "an install in a new window opened a shell")
    check(account.start_up_lines() == 1, f"the start-up file holds the line {account.start_up_lines()} times")

    window.type("exit")
    check(window.pid() == first_shell, "exit does not go back to the first shell")


def opens_shell(command, before=None, environment=None, start_up_file=None):
    def case(release, account):
        for path, text in (before or {}).items():
            account.write(path, text)
        window = Window(account, environment and environment(account))
        first_shell = window.pid()
        said = window.install(command(release))
        check(window.pid() != first_shell, "no new shell opened")
        check(NEW_SHELL in said, "the new shell is not announced")
        check(window.finds_anet(release), "anet is not found")
        check(account.start_up_lines(start_up_file) == 1, "the start-up file does not hold the line once")
    return case


def opens_no_shell(command, goes_on=True, prepare=None, as_root=False):
    """`command` gives what is typed; NEXT is what its caller prints after it."""
    def case(release, account):
        window = Window(None if as_root else account)
        first_shell = window.pid()
        if prepare:
            prepare(first_shell)
        said = window.install(command(release, account))
        if goes_on:
            check(window.wait_for("NEXT-3", 30), f"the caller did not go on:\n{window.output}")
        check(window.pid() == first_shell, "a shell opened")
        check(NEW_SHELL not in said, "a shell was announced")
        check(PATH_HINT + PATH_LINES[account.shell] in said, f"the line for this terminal is not printed:\n{said}")
        check(account.start_up_lines() == 1, "the start-up file does not hold the line once")
    return case


NEXT = "echo NEXT-$((1+2))"


def written_script(command):
    def typed(release, account):
        account.write("set-up.sh", f"{command(release, account)}\n{NEXT}\n")
        return f"bash {account.home}/set-up.sh"
    return typed


def over_ssh(command):
    def written(release, account):
        ssh_folder = account.home / ".ssh"
        ssh_folder.mkdir(mode=0o700)
        os.chown(ssh_folder, account.uid, account.uid)
        account.write(".ssh/authorized_keys", (release.folder / "installer-key.pub").read_text())
        return (f"ssh -tt -q -i {release.folder}/installer-key -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "
                f"{account.name}@127.0.0.1 '{command(release)}'")
    return written


def hide_facts(shell_pid):
    run("mount", "--bind", "/dev/null", f"/proc/{shell_pid}/stat")


def without_a_terminal(release, account):
    result = subprocess.run(["sudo", "-u", account.name, "-H", "setsid", "bash", "-c", release.piped],
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=INSTALL_SECONDS)
    check(result.returncode == 0, f"the install ended with {result.returncode}: {result.stderr}")
    check(PATH_HINT + PATH_LINES["bash"] in result.stderr, "the line for this terminal is not printed")
    check(NEW_SHELL not in result.stderr, "a shell was announced")


def failed_install(release, account):
    before = account.files_in_home()
    old_start_up_file = (account.home / ".bashrc").read_bytes()
    window = Window(account)
    first_shell = window.pid()
    window.install(f"bash {release.installer} --archive {release.changed_archive}", "does not match its SHA-256")
    check(window.ask("echo $?") == "1", "a refused install does not end with 1")
    check(window.pid() == first_shell, "a refused install opened a shell")
    check((account.home / ".bashrc").read_bytes() == old_start_up_file, "a refused install changed the start-up file")
    check(account.files_in_home() == before, "a refused install left files in the home folder")
    check(not account.files_outside_home(), "a refused install left files outside the home folder")


def in_tmux(release, account):
    window = Window(account)
    window.type("tmux")
    outer = window.pid()
    window.ask("echo $TMUX")
    window.type("clear")
    window.type(release.piped)
    # tmux redraws its screen, so the messages are read from the shell alone.
    end = time.monotonic() + INSTALL_SECONDS
    while account.start_up_lines() == 0 and time.monotonic() < end:
        time.sleep(0.2)
    check(window.pid() != outer, "no new shell opened")
    check(window.ask("echo $TMUX") != "", "the new shell is not in tmux")
    check(window.finds_anet(release), "anet is not found")


def after_su(release, account):
    window = Window()
    window.type(f"su - {account.name}")
    window.wait_for(rf"{account.name}@", 30)
    check(window.ask("whoami") == account.name, "su did not change the account")
    first_shell = window.pid()
    window.install(release.piped)
    check(window.pid() != first_shell, "no new shell opened")
    check(window.ask("whoami") == account.name, "the new shell is another account's")
    check(window.finds_anet(release), "anet is not found")


def as_file(release, _account=None):
    return release.as_file


def piped(release, _account=None):
    return release.piped


CASES = {
    "typed-bash": ("bash", typed_first_install),
    "typed-zsh": ("zsh", typed_first_install),
    "typed-fish": ("fish", typed_first_install),
    "file-bash": ("bash", opens_shell(as_file)),
    "file-zsh": ("zsh", opens_shell(as_file)),
    "file-fish": ("fish", opens_shell(as_file)),
    "zdotdir": ("zsh", opens_shell(
        piped, before={".zshenv": 'ZDOTDIR="$HOME/.local"\nmkdir -p "$ZDOTDIR"\necho hello from zshenv\n'},
        start_up_file=".local/.zshrc")),
    "xdg-config": ("fish", opens_shell(
        piped, environment=lambda account: {"XDG_CONFIG_HOME": f"{account.home}/settings"},
        start_up_file="settings/fish/conf.d/anet.fish")),
    "last-command": ("bash", opens_shell(lambda release: f"bash -c '{release.as_file}'")),
    "tmux": ("bash", in_tmux),
    "su": ("bash", after_su),
    "script": ("bash", opens_no_shell(written_script(as_file))),
    "script-piped": ("zsh", opens_no_shell(written_script(piped))),
    "bash-c": ("bash", opens_no_shell(lambda release, _: f"bash -c '{release.piped}; {NEXT}'")),
    "sh-c": ("fish", opens_no_shell(lambda release, _: f"sh -c '{release.piped}; {NEXT}'")),
    "background": ("bash", opens_no_shell(lambda release, _: f"{release.as_file} &", goes_on=False)),
    "piped-on": ("bash", opens_no_shell(lambda release, _: f"{release.as_file} 2>&1 | cat", goes_on=False)),
    "facts-hidden": ("bash", opens_no_shell(piped, goes_on=False, prepare=hide_facts)),
    "sudo": ("bash", opens_no_shell(written_script(
        lambda release, account: f"sudo -u {account.name} -H {release.as_file}"), as_root=True)),
    "ssh": ("bash", opens_no_shell(written_script(over_ssh(as_file)), as_root=True)),
    "ssh-piped": ("bash", opens_no_shell(written_script(over_ssh(piped)), as_root=True)),
    "no-terminal": ("bash", without_a_terminal),
    "refused": ("bash", failed_install),
}


def main():
    if len(sys.argv) != 2 or os.geteuid() != 0:
        sys.exit(__doc__)
    folder = pathlib.Path(tempfile.mkdtemp(prefix="anet-terminal-test-", dir="/opt"))
    release = Release(pathlib.Path(sys.argv[1]).resolve(), folder)
    os.makedirs("/run/sshd", exist_ok=True)
    run("/usr/sbin/sshd", "-o", "ListenAddress=127.0.0.1", "-o", "MaxStartups=50")
    accounts = {name: Account(f"t-{name}", shell) for name, (shell, _) in CASES.items()}
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(CASES), 2 * os.cpu_count())) as pool:
        running = {pool.submit(case, release, accounts[name]): name for name, (_, case) in CASES.items()}
        for done in concurrent.futures.as_completed(running):
            error = done.exception()
            print(f"{'FAIL' if error else 'pass'} {running[done]}", flush=True)
            if error:
                failed.append(running[done])
                traceback.print_exception(error)
    if failed:
        sys.exit(f"install.sh in a terminal: {len(failed)} of {len(CASES)} cases failed: {', '.join(failed)}")
    print(f"install.sh in a terminal: ALL {len(CASES)} CASES PASSED")


main()
