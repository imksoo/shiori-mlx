# Local single-request Gemma 4 verifier. Source: decode-lab/greedy.py and project.py.
class _PositionedGreedy:
    def __init__(self, sampler):
        self._sample=sampler

    def __call__(self, logits):
        return self._sample(logits)

    def sample_target(self, logprobs, *, row_ids, positions):
        if (not positions or len(positions)!=len(row_ids) or any(row_ids)
                or len(positions)!=logprobs.shape[0]):
            raise ValueError('Expected single-request, aligned target positions')
        return self._sample(logprobs)

def for_request(sampler, *, gemma_assistant, single, plain_greedy_code):
    if (gemma_assistant and single and plain_greedy_code is not None
            and getattr(sampler,'__code__',None) is plain_greedy_code
            and getattr(sampler,'temp',None)==0 and getattr(sampler,'xtc_probability',None)==0
            and not hasattr(sampler,'sample_target')):
        return _PositionedGreedy(sampler)
    return sampler

from types import FunctionType

def clone(fn, **updates):
    # Avoid rebinding any module, including during a partially evaluated request.
    other=FunctionType(fn.__code__,{**fn.__globals__,**updates},fn.__name__,fn.__defaults__,fn.__closure__)
    other.__kwdefaults__=fn.__kwdefaults__
    return other

def local_rounds(module):
    original=module._speculative_walk_deferred_greedy
    project=module._mtp_logits_from_hidden
    mx=module.mx
    def walk(lm, target_hidden, draft_tokens, sampler, budget, row_id=0, base_position=None):
        if (target_hidden.ndim!=3 or target_hidden.shape[0]!=1 or
                target_hidden.shape[1]!=draft_tokens.shape[1]+1 or
                not 2<=target_hidden.shape[1]<=16 or
                callable(getattr(sampler,'sample_target',None))):
            return original(lm,target_hidden,draft_tokens,sampler,budget,row_id,base_position)
        with mx.stream(module.generation_stream):
            logits=project(lm,target_hidden)
        pos=0
        def take_row(model, hidden):
            nonlocal pos
            if model is not lm or hidden.shape[1]!=1 or pos>=logits.shape[1]:
                raise RuntimeError('Unexpected projection order')
            pos+=1
            return logits[:,pos-1:pos,:]
        sequential=clone(original,_mtp_logits_from_hidden=take_row)
        return sequential(lm,target_hidden,draft_tokens,sampler,budget,row_id,base_position)
    acceptance=clone(module._mtp_acceptance_walk,_speculative_walk_deferred_greedy=walk)
    return clone(module._mtp_rounds,_mtp_acceptance_walk=acceptance)


from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from math import isfinite

MODEL = '@GEMMA4_MODEL_NAME@'
from gemma_engine.settings import SETTINGS as _G4_SETTINGS, checkpoint_dir as _g4_checkpoint_dir
DRAFT = str(_g4_checkpoint_dir(_G4_SETTINGS['draft']))
DISABLED = Path(__import__("os").environ["GEMMA4_ENGINE_FLAGS"]) / 'gemma4-verify-v1.disabled'

@lru_cache(maxsize=1)
def _routes():
    from mlx_vlm.speculative import mtp
    from omlx.speculative import vlm_mtp
    from omlx.utils import sampling
    expected = [(mtp,'3355818634712565de95f2074fca75a30b476c08c8342ade8858e61b75d7801f'),
                (vlm_mtp,'5d444ce4717e09add15bd04b376a322176a616a35cd1a837091c17ae89351758'),
                (sampling,'8045c6e8b5885d154f1a8a03e8579ae259110a720a322c135e00290dfd79ba2c')]
    if any(sha256(Path(mod.__file__).read_bytes()).hexdigest()!=sig for mod,sig in expected):
        return None
    if vlm_mtp._mtp_rounds is not mtp._mtp_rounds:
        return None
    projected = clone(vlm_mtp.run_vlm_mtp_decode,_mtp_rounds=local_rounds(mtp))
    return (vlm_mtp.run_vlm_mtp_decode,projected,sampling.make_sampler(temp=0).__code__,
            sampling.make_sampler(temp=1).__code__)

def select_verifier(decode,sampler,drafter,width,model,constrained):
    standard = (decode,sampler,'standard')
    if (model!=MODEL or constrained or width!=16 or getattr(drafter,'draft_kind',None)!='mtp'
            or str(getattr(drafter,'source_path',''))!=DRAFT or DISABLED.exists()
            or hasattr(sampler,'sample_target') or getattr(sampler,'xtc_probability',None)!=0):
        return standard
    cfg=getattr(drafter.model,'config',None)
    if getattr(cfg,'model_type',None)!='gemma4_assistant':return standard
    routes=_routes()
    if routes is None or decode is not routes[0]:return standard
    base,projected,plain,stochastic=routes
    temp=getattr(sampler,'temp',None)
    if type(temp) not in (float,int) or not isfinite(temp):return standard
    if temp==0:
        greedy=for_request(sampler,gemma_assistant=True,single=True,plain_greedy_code=plain)
        if greedy is not sampler:return base,greedy,'vector'
    if temp>0 and getattr(sampler,'__code__',None) is stochastic:
        return projected,sampler,'project'
    return standard
