"""Observe API and host boundary costs in a separate authentic inference.

MLModel.predict includes native input packing, dispatch, execution and output
unpacking. These cannot be separated by a Python stopwatch and are labeled so.
No operations, model inputs or output arrays are changed.
"""
from collections import defaultdict
import time

class RuntimeProfile:
  def __init__(self, runtime):
    self.runtime=runtime
    self.api=[]
    self.blocks=[]
    self.originals={}

  def __enter__(self):
    from coremltools.models import MLModel
    self.model_class=MLModel
    self.original_predict=MLModel.predict
    owner=self
    def predict(model, data, *args, **kwargs):
      label='other'
      for key,value in vars(owner.runtime).items():
        if value is model: label=key
        elif isinstance(value,dict) and any(item is model for item in value.values()): label=key
      sizes={k:int(getattr(v,'nbytes',0)) for k,v in data.items()}
      activation={'msa_act','msa_mask','pair_act','pair_mask','act','mask'}
      start=time.perf_counter()
      try: return owner.original_predict(model,data,*args,**kwargs)
      finally:
        elapsed=time.perf_counter()-start
        try: native_ns=model.last_predict_duration_in_nano_seconds
        except Exception: native_ns=None
        owner.api.append(dict(model=label,seconds=elapsed,native_predict_ns=native_ns,
            activation_bytes=sum(v for k,v in sizes.items() if k in activation),
            weight_or_other_input_bytes=sum(v for k,v in sizes.items() if k not in activation),
            input_count=len(sizes)))
    MLModel.predict=predict
    for name in ('run_evoformer_block_fused','run_extra_msa_block_fused','run_structure_transition'):
      original=getattr(self.runtime,name)
      self.originals[name]=original
      def block(*args,_name=name,_original=original,**kwargs):
        before=len(owner.api)
        start=time.perf_counter()
        try: return _original(*args,**kwargs)
        finally:
          elapsed=time.perf_counter()-start
          api=sum(x['seconds'] for x in owner.api[before:])
          owner.blocks.append(dict(stage=_name,seconds=elapsed,api_seconds=api,
                                   python_boundary_seconds=elapsed-api))
      setattr(self.runtime,name,block)
    return self

  def __exit__(self,*exc):
    self.model_class.predict=self.original_predict
    for name,original in self.originals.items(): setattr(self.runtime,name,original)

  def report(self,elapsed):
    api=defaultdict(lambda:dict(calls=0,seconds=0.,activation_bytes=0,weight_or_other_input_bytes=0))
    blocks=defaultdict(lambda:dict(calls=0,seconds=0.,api_seconds=0.,python_boundary_seconds=0.))
    for row in self.api:
      item=api[row['model']]
      item['calls']+=1
      for key in ('seconds','activation_bytes','weight_or_other_input_bytes'): item[key]+=row[key]
    for row in self.blocks:
      item=blocks[row['stage']]
      item['calls']+=1
      for key in ('seconds','api_seconds','python_boundary_seconds'): item[key]+=row[key]
    return dict(elapsed_s=elapsed,api_by_model=dict(api),blocks=dict(blocks),
        api_calls=self.api,block_calls=self.blocks,
        native_api_contract='Native packing + dispatch + device execution + unpacking; not device kernel time',
        device_utilization='UNMEASURED',energy='UNMEASURED',
        warning='Separate instrumented inference; excluded from warm speed evidence')
