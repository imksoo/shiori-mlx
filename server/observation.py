"""Numeric-only request observation. No control over decoding or sampling."""
import asyncio
import json
import time
from gemma_engine.group_audit import GroupProbe
from gemma_engine.loop_audit import token_counts,finish_counts
from gemma_engine.passage_audit import passage_counts
from gemma_engine.envelope_audit import envelope_counts


def _written():
    """macOS process counter previously recorded by gemma_engine.runtime."""
    import ctypes
    import os
    try:
        read = ctypes.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage
        read.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
        fields = (ctypes.c_uint64 * 256)()
        if read(os.getpid(), 4, ctypes.byref(fields)) == 0:
            return int(fields[19])
    except (AttributeError, OSError):
        pass
    return None


def _archive_stats(worker):
    try:
        archive = getattr(worker[0], 'archive', None) if worker else None
        return archive.snapshot() if archive else {}
    except Exception:
        return {}


class Audit:
    def __init__(self,state,path,tools,requested):
        self.state=state
        self.path=path
        self.start=time.monotonic()
        self.probe=GroupProbe()
        self.count=0
        self.done=False
        self.row=dict(native_version=1,client_disconnected=0,tool_definitions=len(tools or ()),
                      requested_output_tokens=requested,output_tokens=0)

    def begin(self):
        self.state.current=self
        self.row['queue_seconds']=time.monotonic()-self.start
        self._before = _written()
        self._counters = _archive_stats(getattr(self.state, 'worker', None))

    def end_worker(self):
        # Capture before the next single-owner request can start.
        after = _written()
        before = getattr(self,'_before',None)
        if after is not None and before is not None and after >= before:
            self.row['process_write_bytes_during_request'] = after - before
        current = _archive_stats(getattr(self.state, 'worker', None))
        for name in ('written_bytes','read_bytes','evicted_bytes','evicted','writes','reads',
                     'lru_errors','nearby_skips','capacity_skips','budget_skips','invalid_reads',
                     'deferred','recovery_writes','read_ms','write_ms','errors',
                     'regret_events','regret_tokens','regret_budget_tokens','regret_defer_tokens',
                     'regret_capacity_tokens','regret_nearby_tokens',
                     'regret_evicted_tokens','regret_ram_tokens','regret_unload_tokens'):
            if name in current:
                self.row['ssd_'+name] = current[name] - getattr(self,'_counters',{}).get(name,0)

    def feed(self,text):
        try:
            self.count+=1
            if self.count==1:self.row['first_token_seconds']=time.monotonic()-self.start
            self.probe.feed(text)
        except Exception:
            self.row['group_stream_error']=1

    def terminal(self,prompt,result,source,tokenizer):
        r=self.row
        r.update(prompt_tokens=len(prompt.ids),output_budget_tokens=prompt.limit,
                 output_tokens=len(result.tokens),cached_tokens=result.restored,
                 input_forwarded=result.forwarded,kv_guard_fallbacks=int(getattr(result,'fallback',False)),
                 input_accounted=int(result.forwarded+result.restored==len(prompt.ids)))
        elapsed=time.monotonic()-self.start-r.get('first_token_seconds',0)
        if elapsed>0:r['generation_tokens_per_second']=max(0,len(result.tokens)-1)/elapsed
        try:
            marks=tuple(tokenizer.convert_tokens_to_ids(t) for t in ('<|tool_call>','<tool_call|>'))
            r.update(token_counts(result.tokens,marks))
        except Exception:r['loop_error']=1
        try:
            r.update(passage_counts(source))
            r.update(envelope_counts(source))
        except Exception:r['text_scan_error']=1

    def parsed(self,reply):
        reason=reply['finish_reason']
        calls=len(reply['message'].get('tool_calls',[]))
        self.row.update(gen_end_stop=int(reason=='stop'),gen_end_length=int(reason=='length'),
                        tool_parse_completed=1,tool_calls_returned=calls,
                        tool_calls_parsed=calls,tool_args_valid=calls,response_verified=1)

    def finish(self,sent):
        if self.done:return
        self.done=True
        if self.state.current is self:self.state.current=None
        r=self.row
        sent=bool(sent and not r.get("client_disconnected"))
        r.update(at=int(time.time()),transport_sent=int(sent),completion_version=2,
                 completed=bool(sent and r.get('input_accounted') and r.get('response_verified')
                                and not r.get('gen_end_length')),
                 cleanup_cancelled=int(not sent),end_to_end_seconds=time.monotonic()-self.start)
        if not r['output_tokens']:r['output_tokens']=self.count
        try:
            self.probe.finish()
            r.update(self.probe.numbers(stream=True))
            finish_counts(r)
            numeric={k:v for k,v in r.items() if type(v) in (int,float,bool)}
            self.state.last=numeric
            if self.path:
                with self.path.open('a',encoding='utf8') as f:
                    f.write(json.dumps(numeric,allow_nan=False)+'\n')
        except Exception:
            self.state.audit_errors+=1


class Delivery:
    def __init__(self,app,metrics=None):
        self.path=metrics.with_name("intake.jsonl") if metrics else None
        self.app=app
        self.last_request_id=0

    async def __call__(self,scope,receive,send):
        if scope['type']!='http':
            return await self.app(scope,receive,send)
        state=scope['app'].state
        route={'/v1/chat/completions':1,'/v1/models':2,'/health':3}.get(scope.get('path'),0)
        post=int(scope.get('method')=='POST')
        started=time.time_ns()
        # Local numeric correlation key. The single event loop allocates it
        # before the first await. Never copy a caller's ID or headers.
        request_id=self.last_request_id=max(started//1000,self.last_request_id+1)
        # Own receive only after FastAPI has read the full JSON request. Older
        # StreamingResponse versions also listen, so give them the same signal
        # without creating a second reader on the underlying ASGI channel.
        disconnected=asyncio.Event()
        watcher=None
        finished=False
        def lost():
            if finished or disconnected.is_set():return
            disconnected.set()
            if watcher is None:return
            audit,cancel=scope["native_audit"]
            audit.row["client_disconnected"]=1
            cancel.set()
            scope["cancel_queued"]()
        async def watch():
            try:
                while not finished:
                    message=await receive()
                    if message["type"]=="http.disconnect":
                        lost()
                        return
                    await asyncio.sleep(0)
            except OSError:
                lost()
        def accepted():
            nonlocal watcher
            watcher=asyncio.create_task(watch())
        async def incoming():
            if watcher is None:
                try:
                    message=await receive()
                except OSError:
                    lost()
                    raise
                if message['type']=='http.disconnect':lost()
                return message
            await disconnected.wait()
            return {"type":"http.disconnect"}
        scope['intake_accepted']=accepted
        if post:state.receiving+=1
        sent=False
        status=0
        async def report(event):
            nonlocal sent,status,finished
            if watcher is not None:
                # Also catch queued disconnects between synchronous SSE sends.
                await asyncio.sleep(0)
            if disconnected.is_set():return
            try:
                await send(event)
            except OSError:
                lost()
                raise
            if event['type']=='http.response.start':status=event['status']
            if event['type']=='http.response.body' and not event.get('more_body'):
                # Uvicorn may return http.disconnect *after* normal completion.
                finished=True
                sent=status==200 and not disconnected.is_set()
        try:
            await self.app(scope,incoming,report)
        finally:
            if watcher is not None:watcher.cancel()
            # Avoid retaining the completed worker future and its response
            # through a scope -> callback -> scope reference cycle.
            scope.pop("intake_accepted",None)
            scope.pop("cancel_queued",None)
            if post:state.receiving-=1
            replayed=int(scope.get('intake_accepted_replay',False))
            outcome=dict(request_id=request_id,response_finished=int(finished),
                         client_disconnected=int(disconnected.is_set()),stream_error=0)
            if 'native_audit' in scope:
                audit,cancel=scope['native_audit']
                outcome['stream_error']=audit.row.get('stream_error',0)
                audit.row.update(http_status=status,**outcome)
                cancel.set()
                audit.finish(sent)
            # Once per request, even if the error handler re-raises after
            # sending a 500. Zero means no successful ASGI response start.
            if self.path is not None and not (route in (2,3) and not post and status==200):
                try:
                    row=dict(intake_version=2,at=started//10**6,finished_at=time.time_ns()//10**6,
                             route=route,post=post,accepted=int(watcher is not None or replayed),
                             replayed=replayed,status=status,**outcome)
                    with self.path.open('a',encoding='ascii') as out:
                        out.write(json.dumps(row)+'\n')
                except Exception:
                    state.intake_errors+=1
            if watcher is not None:
                await asyncio.gather(watcher,return_exceptions=True)
