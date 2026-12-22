"""Listener, API key and checkpoint identity helpers shared by the server."""

import asyncio
import hashlib
from ipaddress import IPv4Address
import json
import socket


def identity(model):
    digest = hashlib.sha256()
    weights = sorted(model.glob("*.safetensors"))
    if not weights:
        raise ValueError("The model directory contains no safetensors weights.")
    for name in weights:
        st = name.stat()
        # Darwin reassigns st_dev across boots. Keep stable path, file ID,
        # creation time and modification metadata for each resolved shard.
        digest.update(repr((name.name, str(name.resolve()), st.st_ino,
                            st.st_birthtime, st.st_size, st.st_mtime_ns)).encode())
    for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        path = model / name
        if path.is_file():
            digest.update(name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def listen_profile(root, explicit_hosts):
    profile = root / "listen.json"
    configured = json.loads(profile.read_text()) if profile.is_file() else {}
    hosts = explicit_hosts or configured.get("hosts", ["127.0.0.1"])
    addresses = tuple(dict.fromkeys(IPv4Address(host) for host in hosts))
    if not addresses or any(host.is_unspecified or host.is_multicast for host in addresses):
        raise ValueError("Specify individual IPv4 addresses to listen on.")
    return addresses


def read_api_key(path):
    key = path.read_bytes().strip()
    if not key or len(key) > 4096 or not key.isascii() or any(byte <= 32 or byte == 127 for byte in key):
        raise ValueError("The API key file must contain a single nonempty ASCII token.")
    return key


async def add_ready_listeners(server, pending, port):
    # launchd may start us before Ethernet or Tailscale has its address.
    loop = asyncio.get_running_loop()
    config = server.config
    def protocol():
        return config.http_protocol_class(config=config, server_state=server.server_state,
                                          app_state=server.lifespan.state, _loop=loop)
    for host in tuple(pending):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((str(host), port))
            listener = await loop.create_server(protocol, sock=sock, ssl=config.ssl,
                                                backlog=config.backlog)
        except OSError:
            sock.close()
            continue
        server.servers.append(listener)
        pending.remove(host)
