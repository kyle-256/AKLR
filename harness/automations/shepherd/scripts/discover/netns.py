"""The inside of an agent's sandbox, in a network namespace of its own: bring up loopback, start the process that
relays a local port to the model's unix socket, confine this one with Landlock and a seccomp filter and run the
command.

Landlock does not speak of a file's mode, owner, times or extended attributes, and where the command's user owns a
file, as every file of root's looks to it on a shared mount, the kernel would let it change them. The calls that do
are filtered: they answer that they did it and do nothing. The calls on the kernel's keyrings are refused: no namespace
separates those, and a key the starter holds would be read through them. A new session keyring also leaves the
starter's behind, and where there is a /proc of the sandbox's own, its lists of keys are covered: they name every key
the command's user may view, whatever keyrings the command holds.

    python3 -I netns.py [--keyring=NUMBER] LANDLOCK SOCKET PORT READABLE:READABLE:... WRITABLE COMMAND...
    python3 -I netns.py --new-keyring COUNT ARGUMENT...

A keyring is counted against the user who joins it, and a user may hold only a few: where the sandbox's user holds that
many already, none can be joined for it. Where the job is root, the second form therefore joins the keyring first, so
that it is root's, and runs the ARGUMENTs, whose first COUNT start this file again as the sandbox's user in its
namespaces, with --keyring=NUMBER after those. The first form joins a keyring itself; told a NUMBER, it joins none and
starts only if its session keyring is that one, anonymous and empty.

LANDLOCK is kernel/landlock.py. sandbox.py starts this as the first process of the namespaces. An empty SOCKET: the
command reaches nothing at all. A READABLE may be a directory or one file.

A network namespace does not separate unix sockets that have a path, and Landlock does not say who may connect to
one. The command can therefore make no unix socket at all: what it reaches is the loopback of its own namespace,
where only the relay listens. The relay is a process apart, forked before the confinement, so the command can
neither trace it nor write its memory.
"""

import ctypes
import errno
import importlib.util
import os
import platform
import signal
import socket
import struct
import subprocess
import sys
import threading

PR_SET_PDEATHSIG, PR_SET_SECCOMP, SECCOMP_MODE_FILTER = 1, 22, 2
# how a launch that could not confine its command ends, and how the line that says why begins
NOT_STARTED, SAID = 97, "sandbox not started: "
AUDIT_ARCH_X86_64, X32_SYSCALL = 0xC000003E, 0x40000000
NR_SOCKET, NR_SOCKETPAIR, NR_IO_URING_SETUP = 41, 53, 425
# chmod, fchmod, chown, fchown, lchown, utime, the six of extended attributes, utimes, fchownat, futimesat, fchmodat,
# utimensat, fchmodat2, setxattrat, removexattrat (x86_64)
ATTRIBUTES = (90, 91, 92, 93, 94, 132, 188, 189, 190, 197, 198, 199, 235, 260, 261, 268, 280, 452, 463, 466)
KEYRINGS = (248, 249, 250)  # add_key, request_key, keyctl
# of keyctl, and the number that stands for the caller's session keyring
GET_KEYRING_ID, JOIN_SESSION_KEYRING, DESCRIBE, READ, SESSION_KEYRING = 0, 1, 6, 11, -3
MS_BIND = 4096
# names and descriptions of keys, one line each
KEY_LISTS = ("/proc/keys", "/proc/key-users")
AF_UNIX, AF_INET, AF_INET6, AF_NETLINK, SOCK_STREAM = 1, 2, 10, 16, 1
# All of /dev that the command may use. The rest has other processes' shared memory (/dev/shm) and the machine's devices.
DEVICES = ("/dev/null", "/dev/zero", "/dev/urandom", "/dev/random")
# All of the machine's /proc that the command may read where it has none of its own (sandbox.own_proc): a library that
# asks for the processors reads this. The rest of /proc holds other processes' command lines.
PROC_FILES = ("/proc/cpuinfo",)
ALLOW, ERRNO = 0x7FFF0000, 0x00050000
LOAD, EQUAL, AT_LEAST, AND, RETURN = 0x20, 0x15, 0x35, 0x54, 0x06
# Offsets in struct seccomp_data.
NUMBER, ARCH, FIRST, SECOND = 0, 4, 16, 24

# (operation, value, label where it holds, label where it does not); None is the next line.
FILTER = (
    (LOAD, ARCH),
    (EQUAL, AUDIT_ARCH_X86_64, None, "deny"),  # a 32-bit call has numbers of its own
    (LOAD, NUMBER),
    (AT_LEAST, X32_SYSCALL, "deny", None),
    (EQUAL, NR_IO_URING_SETUP, "absent", None),  # it makes sockets and sets attributes by itself
    *((EQUAL, number, "nothing", None) for number in ATTRIBUTES),
    *((EQUAL, number, "deny", None) for number in KEYRINGS),
    (EQUAL, NR_SOCKET, "socket", None),
    (EQUAL, NR_SOCKETPAIR, "pair", "allow"),
    "socket",
    (LOAD, FIRST),
    (EQUAL, AF_INET, "allow", None),
    (EQUAL, AF_INET6, "allow", None),
    (EQUAL, AF_NETLINK, "allow", "deny"),
    "pair",  # a stream pair is two ends of one pipe; a datagram pair could be sent to any path
    (LOAD, FIRST),
    (EQUAL, AF_UNIX, None, "deny"),
    (LOAD, SECOND),
    (AND, 0xF),
    (EQUAL, SOCK_STREAM, "allow", "deny"),
    "allow",
    (RETURN, ALLOW),
    "deny",
    (RETURN, ERRNO | errno.EPERM),
    "absent",
    (RETURN, ERRNO | errno.ENOSYS),
    "nothing",
    (RETURN, ERRNO),  # no error: the call succeeded
)


def assembled(lines):
    """The filter's ``struct sock_filter``s, jumps to labels counted."""
    at, operations = {}, []
    for line in lines:
        if isinstance(line, str):
            at[line] = len(operations)
        else:
            operations.append(line)
    out = b""
    for n, (operation, value, *jumps) in enumerate(operations):
        offsets = [0 if label is None else at[label] - n - 1 for label in jumps or (None, None)]
        out += struct.pack("=HBBI", operation, *offsets, value)
    return out


def only_ip_sockets(libc):
    """Filter the system calls of this thread and of what it starts, for good. Needs no_new_privs, which the
    Landlock confinement has set."""
    if platform.machine() != "x86_64":
        raise OSError("the socket filter knows the system calls of x86_64 only")
    code = assembled(FILTER)
    held = ctypes.create_string_buffer(code)
    # struct sock_fprog: the number of operations, padded to the pointer's alignment, and where they are
    program = ctypes.create_string_buffer(struct.pack("HxxxxxxP", len(code) // 8, ctypes.addressof(held)))
    if libc.prctl(PR_SET_SECCOMP, ctypes.c_ulong(SECCOMP_MODE_FILTER), program, 0, 0):
        raise OSError(ctypes.get_errno(), "the socket filter was not taken")


def leave_keyrings(libc):
    """Join a new, anonymous session keyring: what the starter's holds is not this process's any more. Its number; None
    where the calls on keyrings are refused, which must then hold for reading the starter's too."""
    arguments = (ctypes.c_long(JOIN_SESSION_KEYRING), ctypes.c_long(0))
    if (number := libc.syscall(ctypes.c_long(KEYRINGS[2]), *arguments)) < 0:
        # where the calls are refused or the kernel has no keys, there is nothing this process can reach by them
        code = ctypes.get_errno()
        if code not in (errno.EPERM, errno.ENOSYS):
            full = (
                ": the user holds as many kernel keys as it may (/proc/key-users)"
                if code == errno.EDQUOT
                else ""
            )
            raise OSError(code, f"no new session keyring could be joined{full}")
        # nothing was left behind: that the starter's is out of reach is looked at, not supposed
        reading = (ctypes.c_long(READ), ctypes.c_long(SESSION_KEYRING), ctypes.c_long(0), ctypes.c_long(0))
        if libc.syscall(ctypes.c_long(KEYRINGS[2]), *reading) >= 0:
            raise OSError(code, "no new session keyring could be joined, and the starter's can still be read")
        return None
    return number


def check_keyring(libc, told):
    """The session keyring must be the one joined for this sandbox before the change of user: the number told, anonymous
    and empty. OSError for anything else."""

    def ask(operation, *arguments):
        session = ctypes.c_long(SESSION_KEYRING)
        found = libc.syscall(ctypes.c_long(KEYRINGS[2]), ctypes.c_long(operation), session, *arguments)
        if found < 0:
            raise OSError(ctypes.get_errno(), "the session keyring could not be looked at")
        return found

    if ask(GET_KEYRING_ID, ctypes.c_long(0)) != told:
        raise OSError("the session keyring is not the one joined for this sandbox")
    # type;uid;gid;permissions;description
    described = ctypes.create_string_buffer(256)
    ask(DESCRIBE, described, ctypes.c_long(len(described)))
    if described.value.split(b";")[4:] != [b"_ses"]:
        raise OSError("the session keyring joined for this sandbox is not an anonymous one")
    if ask(READ, ctypes.c_long(0), ctypes.c_long(0)):
        raise OSError("the session keyring joined for this sandbox holds a key")


def own_keyring(libc, told):
    """See that the session keyring is the sandbox's own: join one, or check the one told of."""
    if told is None:
        leave_keyrings(libc)
    else:
        check_keyring(libc, told)


def join_then_run(count, words):
    """The second form above. OSError is said as any sandbox that could not be set up is."""
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        # the job's death ends this process too, until the change of user sets that again
        libc.prctl(PR_SET_PDEATHSIG, ctypes.c_ulong(signal.SIGKILL), 0, 0, 0)
        number = leave_keyrings(libc)
        # None: there is no keyring to be had here, which the next one finds for itself
        told = [] if number is None else [f"--keyring={number}"]
        os.execvp(words[0], [*words[:count], *told, *words[count:]])
    except OSError as error:
        print(f"{SAID}{error}", file=sys.stderr, flush=True)
        sys.exit(NOT_STARTED)


def cover_key_lists(libc):
    """Show an empty file where this namespace's /proc lists keys."""
    for listed in KEY_LISTS:
        if os.path.exists(listed) and libc.mount(
            b"/dev/null", listed.encode(), None, ctypes.c_ulong(MS_BIND), None
        ):
            raise OSError(ctypes.get_errno(), f"{listed} could not be covered")


def pump(source, target):
    try:
        while data := source.recv(65536):
            target.sendall(data)
    except OSError:
        pass
    finally:
        for end, how in ((target, socket.SHUT_WR), (source, socket.SHUT_RD)):
            try:
                end.shutdown(how)
            except OSError:
                pass


def relay(server, path):
    while True:
        here, _ = server.accept()
        there = socket.socket(socket.AF_UNIX)
        try:
            there.connect(path)
        except OSError:
            here.close()
            continue
        for ends in ((here, there), (there, here)):
            threading.Thread(target=pump, args=ends, daemon=True).start()


def start_relay(server, path):
    """The relay as a process of its own, which holds none of the command's pipes; it ends with the namespace."""
    if os.fork():
        return
    try:
        nothing = os.open(os.devnull, os.O_RDWR)
        for stream in (0, 1, 2):
            os.dup2(nothing, stream)
        relay(server, path)
    finally:
        os._exit(1)


def main(landlock_file, socket_path, port, readable, writable, *command, keyring=None):
    spec = importlib.util.spec_from_file_location("landlock", landlock_file)
    landlock = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(landlock)
    try:
        own_keyring(landlock.libc, keyring)
        readable = readable.split(":")
        # this /proc is the namespace's own (sandbox.own_proc)
        if os.readlink("/proc/self") == str(os.getpid()):
            cover_key_lists(landlock.libc)
        if socket_path:
            subprocess.run(["ip", "link", "set", "lo", "up"], check=True)
            server = socket.create_server(("127.0.0.1", int(port)))
            start_relay(server, socket_path)
            server.close()
        files = [path for path in readable if os.path.isfile(path)]
        landlock.confine(readable, writable, DEVICES, (*PROC_FILES, *files))
        only_ip_sockets(landlock.libc)
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"{SAID}{error}", file=sys.stderr, flush=True)
        sys.exit(NOT_STARTED)
    # Without the handlers' clean-up: the namespace ends with this process.
    os._exit(landlock.run(list(command)))


if __name__ == "__main__":
    first, *others = sys.argv[1:]
    if first == "--new-keyring":
        join_then_run(int(others[0]), others[1:])
    elif first.startswith("--keyring="):
        main(*others, keyring=int(first.removeprefix("--keyring=")))
    else:
        main(first, *others)
