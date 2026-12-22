"""Offline, text-only adapter for OpenAI-style chat histories."""
from copy import deepcopy
from dataclasses import dataclass
import time
from history_guard import normalize_history, render, strip_empty_channel
from tool_protocol import Batch, bind, validate_ids, STOP, RESPONSE, RESPONSE_END, OPEN, CLOSE
from gemma_engine.validate_calls import OutputRejected
from operations import expected_for, predictions
from text_stream import DecodeRejected, GemmaStream, verify_decoder


@dataclass(frozen=True, repr=False)
class Prompt:
    ids: tuple
    limit: int
    stops: frozenset


def load_tokenizer():
    from checkpoint import paths
    from transformers import AutoTokenizer
    directory = paths()[0]
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True,
                                       trust_remote_code=False)
    verify_decoder(tok.backend_tokenizer)
    return bind(tok, directory)


def encode(tokenizer, messages, tools, limit, context):
    rows = deepcopy(messages)
    if not rows or limit < 1:
        raise ValueError('empty input or generation limit')
    for row in rows:
        if row.get('role')=='developer':
            row['role']='system'
        if isinstance(row.get('content'),list):
            parts=row['content']
            if any(not isinstance(p,dict) or p.get('type')!='text' or not isinstance(p.get('text'),str) for p in parts):
                raise ValueError('unsupported content')
            row['content']=''.join(p['text'] for p in parts)
    normalize_history(rows)
    for row in rows:
        if row['role'] not in ('system','assistant','user','tool'):
            raise ValueError('unsupported role')
        if row.get('content') is not None and not isinstance(row['content'],str):
            raise ValueError('text only')
        for call in row.get('tool_calls') or ():
            if not isinstance(call['function']['arguments'],dict):
                raise ValueError('invalid tool arguments')
    rendered=render(tokenizer, rows, tools)
    ids=tuple(tokenizer.encode(rendered,add_special_tokens=False))
    if not ids or len(ids)>=context:
        raise ValueError('context exhausted')
    if getattr(tokenizer, '_gemma_stop_ids', None) != STOP:
        raise ValueError('unverified tokenizer')
    return Prompt(ids,min(limit,context-len(ids)),STOP)


def response(source, tools, *, truncated=False):
    """Do not release partial action batches, including interrupted streams."""
    from types import SimpleNamespace
    from uuid import uuid4
    from gemma_engine.validate_calls import (_expected, _ENVELOPE, validate_calls,
                                             OutputRejected)
    try:
        calls = [
            dict(id='call_'+uuid4().hex, type='function',
                 function=dict(name=name, arguments=args))
            for name,args in _expected(source, None)
        ]
        reason = 'length' if truncated else ('tool_calls' if calls else 'stop')
        item = SimpleNamespace(finish_reason=reason)
        validate_calls(item,tools or [],source,len(calls),calls,0,None)
    except (ValueError,TypeError,KeyError,RecursionError):
        raise OutputRejected() from None
    # SSE holds all output from the first '<'. Clean only the initial
    # empty channel, retaining the original spans for ID/argument checks.
    text = _ENVELOPE.sub('',strip_empty_channel(source))
    if any(tag in text for tag in ('<tool_call|>','</tool_call>','<|tool_call>','<tool_call>')):
        raise OutputRejected()
    from gemma_engine.empty_think import EmptyThinkFilter
    cleaner=EmptyThinkFilter()
    text=cleaner.feed(text)+cleaner.finish()
    msg = dict(role='assistant', content=text or None)
    if calls:
        msg['tool_calls'] = calls
    return dict(message=msg,finish_reason=reason)


def complete(engine, tokenizer, messages, tools, limit, temperature=1.0, top_p=0.95, emit=None, check=None, stop=None, audit=None, expected=None, **sampling):
    expected = expected if expected is not None else expected_for(tools)
    fresh_seed = bool(tools and sampling.get('seed') is None)
    started = getattr(audit, 'start', time.monotonic())
    if fresh_seed:
        from secrets import randbits
        sampling['seed']=randbits(32)
    prompt=encode(tokenizer,messages,tools,limit,engine.context)
    if check: check()
    stops=stop or []
    hold=max(map(len,stops),default=1)-1
    from retry import (TailMonitor, PrefixRun, PeriodicRun, PeriodicRejection,
                       literal_sources, intent, matches, interrupted_target, retry_consistent)
    from gemma_engine.group_audit import GroupProbe

    def decode(part):
        return tokenizer.decode(list(part),skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)
    if audit:
        audit.row.update(retry_attempted=0, retry_matched=0, boundary_resampled=0,
            ngram_size=(sampling.get('penalties') or {}).get('no_repeat_ngram_size',0),
            penalties_active=int(bool(sampling.get('penalties'))),
            top_k_requested=sampling.get('top_k',0), temperature_requested=temperature)
    witness = None
    correcting = False
    retry_text = False
    retry_periodic = False
    retry_call = None
    def check_retry():
        if check:check()
        if time.monotonic()-started >= 570:
            if audit:audit.row['periodic_retry_deadline']=1
            raise PeriodicRejection('periodic_retry_deadline')
    if audit:
        audit.row.update(expected_ops=len(expected.entries),exact_plan=int(bool(expected.entries)),
                         plan_mismatch=0,plan_recovered=0)
    spent = 0
    for trial in range(2):
        if trial and correcting:
            # Greedy decoding of the exact same context would deterministically
            # repeat the error. Give feedback, never inject a fabricated call.
            note=("直前の応答は要求された操作の件数・対象・順序の検査に失敗しました。"
                  "まだ実行されていません。元の依頼を確認し、指定された操作だけを"
                  f"指定順に合計{len(expected.entries)}件、各1回、同じ応答で返してください。"
                  "本文の変更や操作の追加はせず、実行結果は生成しないでください。")
            try:
                updated=encode(tokenizer,[*messages,dict(role='user',content=note)],tools,
                               prompt.limit-spent,engine.context)
            except ValueError:
                raise OutputRejected('cannot_fit_correction') from None
            if audit:audit.row['initial_prompt_tokens']=len(prompt.ids)
            prompt=Prompt(updated.ids,spent+updated.limit,updated.stops)
        decoder = GemmaStream(tokenizer.backend_tokenizer)
        byte_chunks = []
        held = emitted = user_cut = False
        leading = ''
        pending = ''
        monitor = TailMonitor() if tools else None
        run = PrefixRun() if tools and messages[-1].get('role')=='tool' else None
        periodic = PeriodicRun(lambda: literal_sources(messages, expected))
        def send(token):
            nonlocal held, pending, emitted, user_cut, leading
            part=decoder.step(token)
            if audit: audit.feed(part or "")
            if monitor and monitor.push(token): return True
            pending+=part or ''
            if any(s in pending for s in stops):
                user_cut = True
                return True
            if run and run.push(token):
                return True
            # Preserve the existing observation-only contract for requests
            # without tools. Use actual control IDs, never their printed text.
            if token in (OPEN, CLOSE, RESPONSE, RESPONSE_END):
                periodic.reset()
            elif tools and part and periodic.feed(part):
                return True
            if not part: return False
            chunk=pending[:len(pending)-hold] if len(pending)>hold else ''
            pending=pending[len(chunk):]
            if emit and not held and not trial and not expected.entries:
                # ByteFallback can revise an entire run when a later byte is
                # malformed. Monitor it immediately, but do not expose it until
                # the run ends. The HTTP layer sends the verified final suffix.
                if decoder.in_bytes:
                    if chunk:byte_chunks.append(chunk)
                    return False
                if byte_chunks:
                    chunk=''.join(byte_chunks)+chunk
                    byte_chunks.clear()
                prefix,sep,_=chunk.partition('<')
                if tools and not emitted:
                    leading+=prefix
                    if not leading.strip() and len(leading)<=1024:
                        held=bool(sep)
                        return False
                    prefix,leading=leading,''
                if prefix:
                    emit(prefix)
                    emitted=True
                held=bool(sep)
            return False

        # Never constrain tool transitions on the first attempt. A successful
        # mixed reply remains unchanged.
        # Retain the internal-retry cache policy. Text retries do not constrain
        # actions or manufacture any transition to a call token.
        batch = Batch(tokenizer,constrain_transitions=not (retry_text or retry_call)) if trial else None
        if check: check()
        if audit:
            # Rejected calls and disconnects can exit before audit.terminal().
            audit.row.update(prompt_tokens=len(prompt.ids), output_budget_tokens=prompt.limit)
        try:
            result=engine.generate(prompt.ids,limit=prompt.limit-spent,stop_ids=prompt.stops,
                temperature=0.0 if correcting or retry_text else temperature,top_p=top_p,on_token=send,
                check=check_retry if retry_call else check,batch=batch,**sampling)
            decoder.finish()
        except PeriodicRejection:
            raise
        except DecodeRejected as e:
            if audit:
                audit.row.update(decode_rejected=1,decode_in_call=int(bool(monitor and monitor.open)),
                    decode_emitted=int(emitted),decode_incomplete=int(str(e)=='unfinished_utf8'),
                    decode_trial=trial)
            raise
        except OutputRejected:
            if audit: audit.row['boundary_rejected']=1
            raise
        finally:
            if batch and audit:
                audit.row.update(boundary_resampled=batch.resampled, boundary_replay_tokens=batch.replayed,
                                 boundary_orphan_proposals=batch.orphan,
                                 boundary_min_probability_bp=batch.min_mass_bp)
        ids=result.tokens
        if audit:
            for name in ('utf8_resampled','utf8_discarded','utf8_replayed',
                         'mtp_rounds','mtp_wide','mtp_drafted','mtp_accepted','gqa_fast','gqa_fallback',
                         'mtp_projected','mtp_projected_rows','mtp_used_rows','branch_tokens','disk_tokens'):
                audit.row[name]=audit.row.get(name,0)+getattr(result,name,0)
        if (len(ids)>prompt.limit-spent or
            (hasattr(result,'forwarded') and
             (result.forwarded<0 or result.restored<0 or
              result.forwarded+result.restored!=len(prompt.ids)))):
            raise OutputRejected('inference_accounting')
        ended=bool(ids and ids[-1] in prompt.stops)
        if audit:
            audit.row['generated_total']=spent+len(ids)
        periodic_tail = bool(periodic.period and monitor and monitor.closed and not monitor.open)
        if periodic.period and audit:
            audit.row.update(periodic_detected=1, periodic_bytes=periodic.period,
                periodic_span=periodic.span, periodic_in_call=int(bool(monitor and monitor.open)),
                periodic_after_call=int(periodic_tail), periodic_emitted=int(emitted),
                periodic_trial=trial, periodic_at_token=len(ids))
        if (run and run.stalled) or (periodic.period and not periodic_tail):
            # Abandon this uncommitted text. No synthetic end marker or action.
            # A second attempt has the same prompt and only the unspent budget.
            if audit and run and run.stalled:
                audit.row.update(prefix_repeat_detected=1,prefix_repeat_count=run.count)
            # One wholly new draw is equivalent to resubmitting an undelivered
            # request. Never continue an argument, reuse a partial call, retry
            # a fixed seed, or discard a previously closed action.
            if (periodic.period and not trial and fresh_seed and temperature>0
                    and not (emitted or user_cut or ended or stops)
                    and monitor.open and not monitor.closed and ids.count(OPEN)==1
                    and CLOSE not in ids and RESPONSE_END not in ids
                    and 0<len(ids)*2<=prompt.limit and time.monotonic()-started<285
                    and getattr(getattr(audit,'state',None),'pending',1)<=1):
                retry_call=interrupted_target(ids,decode,tools,expected)
                if retry_call:
                    spent=len(ids)
                    sampling['seed']=(sampling['seed']+1)%(1<<32)
                    if audit:
                        audit.row.update(retry_attempted=1,periodic_call_retry=1,
                            initial_output_tokens=spent,initial_call_count=0,
                            initial_restored=result.restored,initial_forwarded=result.forwarded,
                            retry_temperature=temperature)
                        audit.probe=GroupProbe()
                        audit.count=0
                    continue
            if (trial or emitted or user_cut or not temperature or not 0<len(ids)<prompt.limit
                    or ended or OPEN in ids or CLOSE in ids):
                if periodic.period:
                    # Reject the whole request, including earlier calls. Never
                    # reconstruct arguments or regenerate an ambiguous action.
                    raise PeriodicRejection('periodic_generation')
                raise OutputRejected('repeated_tool_prefix')
            retry_text = True
            retry_periodic = bool(periodic.period)
            spent = len(ids)
            if audit:
                audit.row.update(retry_attempted=1,initial_output_tokens=spent,
                                 initial_restored=result.restored,initial_forwarded=result.forwarded,
                                 initial_call_count=0,retry_temperature=0.0)
                if 'first_token_seconds' in audit.row:
                    audit.row['initial_first_token_seconds']=audit.row['first_token_seconds']
                audit.probe=GroupProbe()
                audit.count=0
            continue
        source=decode(ids[:-1] if ended else ids)
        cut=min((source.find(s) for s in stops if s in source),default=None)
        if cut is not None:
            source=source[:cut]
            ended=True
        repeated=bool(monitor and monitor.period) or periodic_tail
        orphan=ids.count(CLOSE)>ids.count(OPEN)>0
        can_retry=(not trial and tools and not emitted and not user_cut and cut is None
                   and (repeated or (orphan and ended)) and 0<len(ids)<prompt.limit)
        if can_retry:
            witness=intent(ids,decode,tools,repeated=repeated)
            correcting=bool(expected.entries and not expected.accepts(witness))
            spent=len(ids)
            if audit:
                audit.row.update(retry_attempted=1,initial_output_tokens=spent,
                    plan_mismatch=int(correcting),
                    initial_restored=result.restored, initial_forwarded=result.forwarded,
                    initial_call_count=len(witness),initial_orphans=ids.count(CLOSE)-len(witness),
                    initial_period=monitor.period,initial_result_boundary=int(ids[-1]==RESPONSE))
                if 'first_token_seconds' in audit.row:
                    audit.row['initial_first_token_seconds']=audit.row['first_token_seconds']
                audit.probe=GroupProbe()
                audit.count=0
            continue
        if audit:
            audit.terminal(prompt,result,source,tokenizer)
            audit.row.update(gen_end_length=int(not ended and not repeated),user_stop_hit=int(cut is not None),
                generated_total=spent+len(ids), tail_period=monitor.period if monitor else 0,
                result_boundary=int(bool(ids) and ids[-1]==RESPONSE),
                turn_boundary=int(bool(ids) and ids[-1]==106),
                eos_boundary=int(bool(ids) and ids[-1]==1),
                first_result_at=ids.index(RESPONSE)+1 if RESPONSE in ids else 0,
                last_call_end=max((i+1 for i,x in enumerate(ids) if x==CLOSE),default=0))
        if repeated:
            if periodic_tail:
                raise PeriodicRejection('periodic_tail')
            raise OutputRejected('repeated_tool_tail')
        if retry_text and not ended:
            raise OutputRejected('incomplete_prefix_retry')
        if user_cut and cut is None:
            raise OutputRejected('inconsistent_stop')
        if cut is not None and (OPEN in ids or CLOSE in ids or RESPONSE in ids):
            raise OutputRejected('stop_inside_batch')
        reply=response(source,tools,truncated=not ended)
        validate_ids(ids,source,reply,tools,decode)
        proposed=predictions(reply)
        if not expected.accepts(proposed):
            if audit:audit.row['plan_mismatch']=1
            if (not trial and expected.entries and ended and not user_cut and cut is None
                    and not emitted and len(ids)<prompt.limit):
                # No output was sent. Discard this entire proposal. Only a
                # newly predicted complete batch can satisfy the caller.
                spent=len(ids)
                correcting=True
                if audit:
                    audit.row.update(retry_attempted=1,initial_output_tokens=spent,
                        initial_call_count=len(proposed),initial_restored=result.restored,
                        initial_forwarded=result.forwarded)
                    audit.probe=GroupProbe()
                    audit.count=0
                continue
            raise OutputRejected('unexpected_batch')
        if retry_call:
            if (not ended or not retry_consistent(retry_call,proposed)
                    or (reply['message'].get('content') or '').strip()):
                raise PeriodicRejection('changed_after_interruption')
        elif trial and not retry_text:
            if correcting:
                if (reply['message'].get('content') or '').strip():
                    raise OutputRejected('unexpected_retry_text')
            elif not matches(witness,reply):
                raise OutputRejected('changed_retry')
        if reply['message'].get('tool_calls'):
            # The exact returned calls must also survive template round-trip.
            msg=deepcopy(reply['message'])
            mock=[dict(role='user',content='test'),msg]+[
                dict(role='tool',tool_call_id=c['id'],content='ok') for c in msg['tool_calls']]
            try:
                normalize_history(mock)
                render(tokenizer,mock,None)
            except (ValueError,KeyError,TypeError,RecursionError):
                raise OutputRejected('unrepresentable_batch') from None
        if audit:
            audit.row['retry_matched']=int(trial and not correcting and not retry_text and not retry_call)
            audit.row['prefix_recovered']=int(retry_text and not retry_periodic)
            audit.row['periodic_recovered']=int(bool(retry_call) or retry_periodic or (
                trial and audit.row.get('periodic_after_call',0)))
            audit.row['plan_recovered']=int(trial and correcting)
            audit.parsed(reply)
        return reply,result
    raise OutputRejected()
