"""Read actual r0 stage timing, coverage and resource observations."""
import json
from pathlib import Path
import statistics
import sys
for filename in sys.argv[1:]:
  r=json.loads(Path(filename).read_text());s=r.get('surgical_main',{})
  print(json.dumps(dict(path=filename,**{k:r.get(k) for k in ('status','error','cold_predict_s','warm_samples','peak_rss_bytes','fallback_counts','native_ane_compile_failed_occurrences','thermal_state_start','thermal_state_end')},
    coverage={k:v for k,v in s.items() if k!='native_timings'},
    native_calls=[dict(wall_s=v['native_wall_s'],stages_s={name:sum(v['stage_s'][i::3]) for i,name in enumerate(('row_col','msa','opm_pair'))},backing_matches=v['backing_matches']) for v in s.get('native_timings',[])]),indent=2))
