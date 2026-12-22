"""Offline 31B loader. Never starts or contacts a service."""
import json

from gemma_engine.settings import SETTINGS, checkpoint_dir


def paths():
    target = checkpoint_dir(SETTINGS['model'])
    draft = checkpoint_dir(SETTINGS['draft'])
    main, aux = [json.loads((p/'config.json').read_bytes()) for p in (target, draft)]
    cfg = main['text_config']
    if (main['model_type'] != 'gemma4' or main['quantization']['bits'] != 8
            or cfg['num_hidden_layers'] != 60 or cfg['sliding_window'] != 1024
            or cfg['num_kv_shared_layers'] or aux['model_type'] != 'gemma4_assistant'
            or aux['backbone_hidden_size'] != cfg['hidden_size']
            or aux['text_config']['vocab_size'] != cfg['vocab_size']):
        raise ValueError('unexpected Gemma 4 configuration')
    for folder in (target,draft):
        if not any(folder.glob('*.safetensors')):
            raise FileNotFoundError('missing local checkpoint')
    return target, draft


def generation_defaults():
    """Load sampling defaults from the local model at app startup."""
    target,_=paths()
    cfg=json.loads((target/'generation_config.json').read_bytes())
    k,p,temp=cfg['top_k'],cfg['top_p'],cfg['temperature']
    if (cfg.get('do_sample') is not True or type(k) is not int or not 0<=k<=262144
            or type(p) not in (int,float) or not 0<p<=1
            or type(temp) not in (int,float) or not 0<temp<=2):
        raise ValueError('invalid checkpoint generation defaults')
    return dict(top_k=k,top_p=float(p),temperature=float(temp))


def load(*, mtp_width=16, draft_gqa=True, project_mtp=True):
    from mlx_vlm.utils import load_model
    from mlx_vlm.speculative import load_drafter
    from engine import Engine
    import mlx.core as mx
    target, draft = paths()
    model = load_model(target, lazy=True).language_model
    assistant, kind = load_drafter(str(draft), lazy=True)
    if kind != 'mtp':
        raise ValueError('wrong drafter kind')
    mx.eval(model.parameters(), assistant.parameters())
    from memory import Guard
    engine=Engine(model, assistant, budget=16<<30, context=131072, multi=True,
                  mtp_width=mtp_width, draft_gqa=draft_gqa, project_mtp=project_mtp)
    engine.guard=Guard()
    engine.guard()
    return engine


if __name__ == '__main__':
    paths()
    print('local target and assistant configuration OK')
