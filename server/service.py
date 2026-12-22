"""Server entry point. `check` validates settings and files without loading the model."""
import argparse
import errno
import fcntl
import os
import socket
import sys
from contextlib import ExitStack
from pathlib import Path

here=Path(__file__).resolve().parent
root=here.parent
sys.path[:0]=[str(here),str(root),str(root/'.runtime/site-packages')]
os.environ['HF_HUB_OFFLINE']='1'
from gemma_engine.cli import listen_profile,read_api_key,add_ready_listeners
from gemma_engine.settings import SETTINGS
from http_app import create
from checkpoint import load,paths
from conversation import load_tokenizer


def factory(storage_root=root/'.native-data'):
    import psutil
    import mlx.core as mx
    from storage import enable
    if psutil.virtual_memory().available<78<<30:
        raise MemoryError('insufficient headroom')
    mx.set_memory_limit(60<<30)
    mx.set_cache_limit(2<<30)
    engine=load()
    ledger=root/'.data/kv-budget.sqlite' if storage_root==root/'.native-data' else None
    enable(engine,storage_root,ledger)
    return engine,load_tokenizer()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['check','serve'])
    args=parser.parse_args()
    hosts=listen_profile(root,None)
    key_file=Path(SETTINGS['api_key_file']).expanduser()
    if not key_file.is_file():
        raise SystemExit(f'API key file not found: {key_file}. Create it (see README) or set api_key_file.')
    key=read_api_key(key_file)
    port=SETTINGS['port']
    try:
        paths()
    except (OSError,ValueError,KeyError) as error:
        raise SystemExit('Model or drafter not usable: '+str(error)+
                         f". Download them, e.g. hf download {SETTINGS['model']} and"
                         f" hf download {SETTINGS['draft']}, or set model/draft.") from None
    (root/'.data').mkdir(mode=0o700,exist_ok=True)
    from storage import CacheBudget
    budget=CacheBudget(root/'.data/kv-budget.sqlite') if args.mode=='serve' else None
    app=create(factory,key.decode('ascii'),metrics=root/'.data/metrics.jsonl',budget=budget)
    if args.mode=='check':
        load_tokenizer()
        assert not any(m.startswith('omlx') for m in sys.modules)
        print('configured hosts',len(hosts),'routes',len(app.routes),'check OK')
        return
    import uvicorn
    os.umask(0o077)
    with ExitStack() as stack:
        lock=stack.enter_context((root/'.data/server.lock').open('a+b'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pending=set()
        sockets=[]
        for host in hosts:
            sock=stack.enter_context(socket.socket(socket.AF_INET,socket.SOCK_STREAM))
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            try:sock.bind((str(host),port))
            except OSError as e:
                if e.errno!=errno.EADDRNOTAVAIL:raise
                pending.add(host)
                sock.close()
                continue
            sockets.append(sock)
        if not sockets:raise RuntimeError('no address ready')
        class Server(uvicorn.Server):
            async def on_tick(self,counter):
                exiting=await super().on_tick(counter)
                if not exiting and pending and counter%50==0:
                    await add_ready_listeners(self,pending,port)
                return exiting
        config=uvicorn.Config(app,host=str(hosts[0]),port=port,access_log=False,
                              proxy_headers=False,timeout_graceful_shutdown=45,log_level='warning')
        Server(config).run(sockets=sockets)


if __name__=='__main__':
    main()
