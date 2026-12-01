"""Print measured candidate summaries without dropping failed gates."""
import json
from pathlib import Path
import sys
for name in sys.argv[1:]:
  r=json.loads(Path(name).read_text())
  print(json.dumps(dict(path=name,**{k:v for k,v in r.items() if k not in ('models','source_sha256')},models=[{k:v for k,v in m.items() if k!='compute_plan'} for m in r.get('models',[])]),indent=2))
