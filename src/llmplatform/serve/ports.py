"""Pick a free port, and tell whose process listens on one."""

import os
import random
import socket
import subprocess
from pathlib import Path

# ============= Constants =============

# below the ports that systems hand out for outgoing connections, so only a server can take one
FIRST_PORT, LAST_PORT = 20000, 29999
ATTEMPTS = 100
PROC = Path("/proc")
LISTENING = "0A"


# ============= Free ports =============


def is_free(port: int) -> bool:
    """Return whether a server could open the port on this machine now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def free_ports(count: int) -> list[int]:
    """
    Return different free ports.

    They are drawn at random and not with a seed, so that jobs which start together on one machine
    do not draw the same one.
    """
    numbers = range(FIRST_PORT, LAST_PORT + 1)
    candidates = random.SystemRandom().sample(numbers, min(ATTEMPTS, len(numbers)))
    ports = [port for port in candidates if is_free(port)][:count]
    if len(ports) < count:
        raise RuntimeError(f"no {count} free ports between {FIRST_PORT} and {LAST_PORT}")
    return ports


# ============= Owners =============


def _listening_sockets(port: int) -> set[str]:
    """Return the inodes of all sockets that listen on a port, from the tables of Linux."""
    inodes = set()
    for name in ("tcp", "tcp6"):
        table = PROC / "net" / name
        lines = table.read_text().splitlines()[1:] if table.is_file() else []
        for fields in map(str.split, lines):
            if fields[3] == LISTENING and int(fields[1].rsplit(":", 1)[1], 16) == port:
                inodes.add(fields[9])
    return inodes


def _sockets_of_session(session: int) -> set[str]:
    """Return the inodes of all sockets that the processes of a session have open, on Linux."""
    inodes = set()
    for folder in PROC.glob("[0-9]*"):
        try:
            # the name of the program is in parentheses and can hold spaces
            state = (folder / "stat").read_text().rsplit(")", 1)[1].split()
            if int(state[3]) != session:
                continue
            targets = [os.readlink(link) for link in (folder / "fd").iterdir()]
        except OSError:
            # a process that has ended or belongs to another user
            continue
        inodes |= {target[8:-1] for target in targets if target.startswith("socket:[")}
    return inodes


def _session_of(process: int) -> int | None:
    try:
        return os.getsid(process)
    except OSError:
        return None


def listener_problem(port: int, session: int) -> str | None:
    """
    Return why a port is not served by the processes of a session alone, or ``None`` when it is.

    A second listener matters as well: vLLM lets servers of one user share a port, and the system
    then divides the requests between them.
    """
    if PROC.is_dir():
        sockets = _listening_sockets(port)
        others = sockets - _sockets_of_session(session)
    else:
        command = ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"]
        found = subprocess.run(command, capture_output=True, text=True, check=False).stdout
        sockets = set(found.split())
        others = {process for process in sockets if _session_of(int(process)) != session}
    if not sockets:
        return f"no process that listens on port {port} could be found"
    return f"port {port} belongs to another process" if others else None
