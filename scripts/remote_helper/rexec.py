#!/usr/bin/env python3
"""Local helper: execute commands / transfer files on the Ascend container
through the verified jump host (none auth) + target (password auth) chain.

Usage:
  rexec.py exec <local_script_file> [timeout_s]
  rexec.py put  <local_file> <remote_path>
  rexec.py get  <remote_path> <local_file>
  rexec.py cmd  "<one-line shell command>" [timeout_s]

All remote writes are the caller's responsibility; this helper only transports.
"""
import os
import sys
import socket
import time
import paramiko

# All connection details are read from environment variables.
#   JUMP_HOST / JUMP_PORT / JUMP_USER   e.g. jt_xxx:token@host  -> user part before ':'
#   TARGET_HOST / TARGET_PORT / TARGET_USER / TARGET_PASS
# Set them in your shell; NEVER commit real values.
JUMP_HOST = os.environ.get('JUMP_HOST', '<JUMP_HOST>')
JUMP_PORT = int(os.environ.get('JUMP_PORT', '2234'))
JUMP_USER = os.environ.get('JUMP_USER', '<JUMP_USER>:<TOKEN>')
TARGET_HOST = os.environ.get('TARGET_HOST', '<TARGET_HOST>')
TARGET_PORT = int(os.environ.get('TARGET_PORT', '22'))
TARGET_USER = os.environ.get('TARGET_USER', 'root')
TARGET_PASS = os.environ.get('TARGET_PASS', '')



def connect():
    s = socket.create_connection((JUMP_HOST, JUMP_PORT), timeout=20)
    tr = paramiko.Transport(s)
    tr.start_client()
    tr.auth_none(JUMP_USER)
    chan = tr.open_channel('direct-tcpip', (TARGET_HOST, TARGET_PORT), ('0.0.0.0', 0))
    t2 = paramiko.Transport(chan)
    t2.start_client()
    t2.auth_password(TARGET_USER, TARGET_PASS)
    return t2


def do_exec(t2, cmd, timeout=1200):
    ch = t2.open_session()
    ch.settimeout(timeout)
    ch.exec_command(cmd)
    out = bytearray()
    err = bytearray()
    deadline = time.time() + timeout
    while True:
        progressed = False
        while ch.recv_ready():
            out += ch.recv(65536)
            progressed = True
        while ch.recv_stderr_ready():
            err += ch.recv_stderr(65536)
            progressed = True
        if ch.exit_status_ready() and not ch.recv_ready() and not ch.recv_stderr_ready():
            break
        if time.time() > deadline:
            ch.close()
            sys.stdout.buffer.write(bytes(out))
            sys.stderr.buffer.write(bytes(err))
            print('\n[rexec] TIMEOUT', flush=True)
            return 124
        if not progressed:
            time.sleep(0.05)
    status = ch.recv_exit_status()
    sys.stdout.buffer.write(bytes(out))
    sys.stdout.flush()
    if err:
        sys.stderr.buffer.write(bytes(err))
        sys.stderr.flush()
    print(f'\n[rexec] EXIT={status}', flush=True)
    return status


def main():
    mode = sys.argv[1]
    t2 = connect()
    if mode == 'exec':
        path = sys.argv[2]
        timeout = int(sys.argv[3]) if len(sys.argv) > 3 else 1200
        with open(path, 'r', encoding='utf-8') as f:
            cmd = f.read()
        rc = do_exec(t2, cmd, timeout)
    elif mode == 'cmd':
        cmd = sys.argv[2]
        timeout = int(sys.argv[3]) if len(sys.argv) > 3 else 1200
        rc = do_exec(t2, cmd, timeout)
    elif mode == 'put':
        import base64
        local, remote = sys.argv[2], sys.argv[3]
        with open(local, 'rb') as f:
            b64 = base64.b64encode(f.read()).decode('ascii')
        do_exec(t2, f'mkdir -p "$(dirname "{remote}")"; : > "{remote}.b64"')
        for i in range(0, len(b64), 600):
            do_exec(t2, f'printf %s "{b64[i:i+600]}" >> "{remote}.b64"')
        do_exec(t2, f'base64 -d "{remote}.b64" > "{remote}" && chmod 644 "{remote}" && rm -f "{remote}.b64"')
        print(f'[rexec] PUT {remote} OK ({len(b64)} b64 chars)')
        rc = 0
    elif mode == 'get':
        import base64
        remote, local = sys.argv[2], sys.argv[3]
        ch = t2.open_session()
        ch.settimeout(120)
        ch.exec_command(f'base64 -w0 "{remote}"')
        out = b''
        while True:
            if ch.recv_ready():
                out += ch.recv(65536)
            if ch.exit_status_ready() and not ch.recv_ready():
                break
            time.sleep(0.05)
        data = base64.b64decode(out)
        with open(local, 'wb') as f:
            f.write(data)
        print(f'[rexec] GET {remote} -> {local} OK ({len(data)} bytes)')
        rc = 0
    else:
        print('unknown mode', file=sys.stderr)
        rc = 2
    t2.close()
    sys.exit(rc)


if __name__ == '__main__':
    main()
