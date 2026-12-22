"""Experimental ASGI app. No listener or service installed."""
import asyncio
import hmac
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse
from observation import Audit,Delivery
from conversation import complete
from operations import expected_for
import resend
from gemma_engine import MODEL_ID
from gemma_engine.request import Chat, controls
from gemma_engine.validate_calls import OutputRejected
from retry import PeriodicRejection
from text_stream import DecodeRejected


def create(factory, key, *, idle_seconds=900,metrics=None,budget=None):
    if not key:
        raise ValueError('missing key')
    from checkpoint import generation_defaults
    defaults=generation_defaults()
    @asynccontextmanager
    async def lifespan(app):
        with ThreadPoolExecutor(max_workers=1) as pool:
            app.state.pool = pool
            state=app.state
            state.current=None
            state.last={}
            state.audit_errors=0
            state.intake_errors=0
            state.receiving=0
            state.worker=None
            state.replies=resend.Ledger()
            state.pending=0
            state.unloading=False
            state.last_done=time.monotonic()
            def release():
                import gc
                import sys
                state.worker=None
                gc.collect()
                if 'mlx.core' in sys.modules:
                    sys.modules['mlx.core'].clear_cache()
            async def reap():
                while True:
                    await asyncio.sleep(min(5,max(.05,idle_seconds)))
                    if (idle_seconds and state.worker is not None and not state.pending
                            and time.monotonic()-state.last_done>=idle_seconds):
                        state.unloading=True
                        try:await asyncio.get_running_loop().run_in_executor(pool,release)
                        finally:state.unloading=False
            task=asyncio.create_task(reap())
            try:yield
            finally:
                task.cancel()
                await asyncio.gather(task,return_exceptions=True)
                await asyncio.get_running_loop().run_in_executor(pool,release)
    class ObservedAPI(FastAPI):
        def build_middleware_stack(self):
            # ServerErrorMiddleware sends the default 500 outside user middleware.
            return Delivery(super().build_middleware_stack(), metrics=metrics)

    app=ObservedAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)

    def auth(req):
        if not hmac.compare_digest(req.headers.get('authorization','').encode(),
                                   ('Bearer '+key).encode()):
            raise HTTPException(401,'unauthorized')

    @app.get('/health')
    async def health(req:Request):
        auth(req)
        state=app.state
        cur=state.current
        disk = {}
        if state.worker is not None and not state.unloading:
            try:
                archive = getattr(state.worker[0], "archive", None)
                if archive is not None:
                    disk = archive.snapshot()
            except Exception:
                disk = dict(unavailable=1)
        return dict(ssd_cache=disk,write_budget=budget.snapshot() if budget else {},last=state.last,audit_errors=state.audit_errors,
                    receiving=state.receiving,intake_errors=state.intake_errors,intake_version=2,
                    current_repetition=cur.probe.snapshot(cur.count) if cur else {},
                    active=int(state.pending>0),waiting=max(0,state.pending-1),
                    loaded=state.worker is not None,unloading=state.unloading,
                    model=MODEL_ID,native_version=1,engine_revision="delivery-20261220-v3.9",
                    generation_defaults=defaults)

    @app.get('/v1/models')
    async def models(req:Request):
        auth(req)
        return dict(object='list',data=[dict(id=m,object='model') for m in ('gemma4',MODEL_ID)])

    @app.post('/v1/chat/completions')
    async def chat(req:Request):
        auth(req)
        state=app.state
        try:
            raw=resend.body(await req.body())
            if not isinstance(raw,dict):raise ValueError()
            ticket,previous=state.replies.lookup(req.headers,raw)
            if previous is not None:
                req.scope['intake_accepted_replay']=True
                return previous
            # Explicit top_k=0 disables top-k. Only fill missing settings.
            body=Chat.model_validate({**defaults,**raw})
            if body.model not in ('gemma4',MODEL_ID):
                raise HTTPException(404,'unknown model')
            # controls() projects each message onto a small set of fields.
            # Reject parallel histories before this projection loses them.
            if any(row.get(k) for row in body.messages
                   for k in ('tool_responses','reasoning','reasoning_content','function_call')):
                raise HTTPException(400,'unsupported chat history representation')
            messages,tools,settings=controls(body)
            if 'expected_tool_calls' in raw and raw['expected_tool_calls'] is None:
                raise ValueError()
            expected=expected_for(tools,provided=raw.get('expected_tool_calls'))
            penalties={k:settings[k] for k,default in (
                ('repetition_penalty',1),('presence_penalty',0),('frequency_penalty',0),
                ('repetition_context_size',None),('no_repeat_ngram_size',0),('ngram_window',None))
                if settings.get(k,default)!=default}
            data=body.model_dump()
            reuse=req.headers.get('X-oMLX-Cache-Store','').lower()!='off'
        except (ValueError,KeyError,TypeError,RecursionError,OutputRejected):
            raise HTTPException(400,'invalid request or unsupported sampling')
        from threading import Event
        if state.pending>=4:
            raise HTTPException(429,'busy')
        loop=asyncio.get_running_loop()
        stream=bool(data.get('stream'))
        cancelled=Event()
        audit=Audit(state,metrics,tools,body.max_tokens)
        # Legacy metric. Tool declarations now pass through unchanged.
        audit.row['edit_schema_narrowed']=0
        audit.row.update(top_k_explicit=int("top_k" in raw),top_p_effective=body.top_p,
                         top_k_effective=body.top_k,temperature_effective=body.temperature)
        req.scope["native_audit"]=(audit,cancelled)
        chunks=asyncio.Queue()
        def check():
            if cancelled.is_set():
                raise InterruptedError()

        def emit(text):
            check()
            loop.call_soon_threadsafe(chunks.put_nowait,text)
        def run():
            try:
                check()
                audit.begin()
                if state.worker is None:state.worker=factory()
                check()
                return complete(*state.worker,messages,tools,body.max_tokens,
                                body.temperature,body.top_p,emit if stream and not ticket else None,check,
                                expected=expected,
                                audit=audit,penalties=penalties,stop=settings["stop"],seed=body.seed,top_k=body.top_k,min_p=body.min_p,reuse=reuse)
            finally:
                try:
                    audit.end_worker()
                except Exception:
                    audit.row['worker_observation_error']=1
                if stream:loop.call_soon_threadsafe(chunks.put_nowait,None)
        # Cancel only work still waiting in the executor. Running work owns
        # its slot until check() observes cancellation and the worker exits.
        submitted=state.pool.submit(run)
        future=asyncio.wrap_future(submitted)
        def cancel_queued():
            if submitted.cancel() and stream:
                chunks.put_nowait(None)
        req.scope["cancel_queued"]=cancel_queued
        state.pending+=1
        req.scope["intake_accepted"]()
        def done(f):
            state.pending-=1
            state.last_done=time.monotonic()
            if not f.cancelled():f.exception()
        future.add_done_callback(done)
        header=dict(id='chatcmpl-'+uuid4().hex,model='gemma4',created=int(time.time()))
        def usage(result):
            n=result.forwarded+result.restored
            out=audit.row.get('generated_total',len(result.tokens))
            return dict(prompt_tokens=n,completion_tokens=out,
                        total_tokens=n+out,prompt_tokens_details={'cached_tokens':result.restored})
        async def finish():
            try:
                result=await asyncio.shield(future)
                check()
                return result
            except asyncio.CancelledError:
                if submitted.cancelled() and audit.row['client_disconnected']:
                    raise HTTPException(499,'client disconnected')
                raise
            except InterruptedError:
                if not cancelled.is_set():raise
                raise HTTPException(499,'client disconnected')
            except PeriodicRejection:
                audit.row['periodic_rejected']=1
                raise HTTPException(502,'repetitive generation interrupted')
            except DecodeRejected:
                raise HTTPException(502,'invalid generated token encoding') from None
            except OutputRejected:
                audit.row['tool_parser_errors']=1
                raise HTTPException(502,'invalid generated tool call')
            except (ValueError,KeyError,TypeError):
                raise HTTPException(400,'invalid input')
            except MemoryError:
                audit.row['memory_aborted']=1
                raise HTTPException(503,'memory limit')
        try:
            if ticket:
                state.replies.reserve(ticket)
                try:
                    choice,result=await finish()
                    check()
                    if choice['finish_reason']=='length':
                        raise HTTPException(502,'incomplete response')
                    frame=resend.encode(header,choice,usage(result),stream,
                                        (data.get('stream_options') or {}).get('include_usage'))
                    return state.replies.commit(ticket,frame,stream)
                finally:
                    state.replies.release(ticket)
            first=await chunks.get() if stream else None
            if first is None:
                choice,result=await finish()
                if not stream:
                    return dict(**header,object='chat.completion',choices=[dict(index=0,**choice)],usage=usage(result))
        except BaseException:
            cancelled.set()
            cancel_queued()
            raise
        def event(delta,reason=None):
            frame=dict(**header,object='chat.completion.chunk',
                       choices=[dict(index=0,delta=delta,finish_reason=reason)])
            return 'data: '+json.dumps(frame)+'\n\n'
        async def events():
            try:
                sent=[]
                piece=first
                while piece is not None:
                    delta={'content':piece}
                    if not sent:delta['role']='assistant'
                    sent.append(piece)
                    yield event(delta)
                    piece=await chunks.get()
                final,res=await finish()
                msg=final['message']
                full=msg.get('content') or ''
                prefix=''.join(sent)
                if not full.startswith(prefix):
                    raise OutputRejected()
                delta={} if sent else {'role':'assistant'}
                if full[len(prefix):]:delta['content']=full[len(prefix):]
                if msg.get('tool_calls'):
                    delta['tool_calls']=[dict(index=i,**c) for i,c in enumerate(msg['tool_calls'])]
                if delta:yield event(delta)
                yield event({},final['finish_reason'])
                if (data.get('stream_options') or {}).get('include_usage'):
                    yield 'data: '+json.dumps(dict(**header,object='chat.completion.chunk',
                                                    choices=[],usage=usage(res)))+'\n\n'
                yield 'data: [DONE]\n\n'
            except Exception:
                audit.row['response_verified']=0
                audit.row['stream_error']=1
                yield 'data: {"error":{"message":"generation interrupted"}}\n\n'
            finally:
                cancelled.set()
        return StreamingResponse(events(),media_type='text/event-stream')
    return app
