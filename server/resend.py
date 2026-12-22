"""Bounded event-loop-only replay store, keyed by the caller. No disk writes."""
import hashlib
import json
import re
import time
from dataclasses import dataclass
from fastapi import HTTPException, Response


def unique_fields(items):
    record=dict(items)
    if len(items)!=len(record):raise ValueError('duplicate JSON key')
    return record


def body(raw):
    def invalid(_):raise ValueError('invalid number')
    return json.loads(raw,object_pairs_hook=unique_fields,parse_constant=invalid)


def fingerprint(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':'),
                                    allow_nan=False).encode()).digest()


@dataclass
class Record:
    digest: bytes
    expires: float = 0
    frame: bytes | None = None
    stream: bool = False


class Ledger:
    """All entries are scoped to one single-key API instance."""
    def __init__(self,*,capacity=512,budget=16<<20,ttl=3600,now=time.monotonic):
        self.entries={}
        self.capacity=capacity
        self.budget=budget
        self.ttl=ttl
        self.now=now
        self.bytes=0

    def lookup(self,headers,raw):
        values=headers.getlist('idempotency-key')
        if not values:return None,None
        if len(values)!=1 or not re.fullmatch('[a-zA-Z0-9_.:-]{1,128}',values[0]):
            raise HTTPException(400,'invalid Idempotency-Key')
        key=hashlib.sha256(values[0].encode()).digest()
        digest=fingerprint(raw)
        now=self.now()
        for name,r in list(self.entries.items()):
            if r.frame is not None and now>=r.expires:
                self.bytes-=len(r.frame)
                del self.entries[name]
        r=self.entries.get(key)
        if r is None:
            if len(self.entries)>=self.capacity:raise HTTPException(503,'retry ledger full')
            return (key,Record(digest)),None
        if r.digest!=digest:raise HTTPException(409,'key used for a different request')
        if r.frame is None:raise HTTPException(409,'request in progress',headers={'Retry-After':'2'})
        return None,self.response(r,True)

    def reserve(self,ticket):
        key,r=ticket
        if key in self.entries:raise HTTPException(409,'request in progress')
        self.entries[key]=r

    def release(self,ticket):
        key,r=ticket
        if self.entries.get(key) is r and r.frame is None:
            del self.entries[key]

    def commit(self,ticket,frame,stream):
        key,r=ticket
        if self.entries.get(key) is not r or r.frame is not None:
            raise HTTPException(409,'request in progress')
        if len(frame)+self.bytes>self.budget:
            raise HTTPException(503,'retry ledger capacity')
        r.expires=self.now()+self.ttl
        r.frame,r.stream=frame,stream
        self.bytes+=len(frame)
        return self.response(r,False)

    @staticmethod
    def response(r,hit):
        return Response(content=r.frame,media_type='text/event-stream' if r.stream else 'application/json',
            headers={'Cache-Control':'no-store','Idempotency-Replayed':'true' if hit else 'false'})


def encode(header,choice,usage,stream,include_usage):
    def packet(name,choices,**more):
        return json.dumps(dict(**header,object=name,choices=choices,**more),
                          allow_nan=False,separators=(',',':')).encode()
    if not stream:
        return packet('chat.completion',[dict(index=0,**choice)],usage=usage)
    msg=dict(choice['message'])
    if msg.get('tool_calls'):
        msg['tool_calls']=[dict(index=i,**call) for i,call in enumerate(msg['tool_calls'])]
    if msg.get('content') is None:msg.pop('content',None)
    parts=[packet('chat.completion.chunk',[dict(index=0,delta=msg,finish_reason=None)]),
           packet('chat.completion.chunk',[dict(index=0,delta={},finish_reason=choice['finish_reason'])])]
    if include_usage:parts.append(packet('chat.completion.chunk',[],usage=usage))
    return b''.join(b'data: '+p+b'\n\n' for p in parts+[b'[DONE]'])
