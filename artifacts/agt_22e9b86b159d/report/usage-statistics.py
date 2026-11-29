"""Read-only usage evidence. Credentials are used in headers and never emitted."""
import argparse,datetime,json,pathlib,urllib.request,urllib.parse,time
ap=argparse.ArgumentParser();ap.add_argument('metric',choices=['tokens','projects']);a=ap.parse_args()
cfg=json.loads((pathlib.Path.home()/'.config/durian/client.json').read_text())
def get(path):
 req=urllib.request.Request(cfg['url'].rstrip('/')+path,headers={'Authorization':'Bearer '+cfg['token']})
 for attempt in range(2):
  try:
   with urllib.request.urlopen(req,timeout=120) as r:return json.load(r)
  except Exception:
   if attempt:raise
if a.metric=='projects':
 data=get('/projects');raw=[{k:p.get(k) for k in ['id','phase','status']} for p in data['projects']]
 result={'metric':'Projects completed','value':sum(p['phase']=='accepted' or p['status'] in ['accepted','completed','done'] for p in raw),'unit':'projects','definition':'Registered projects with accepted phase or explicit accepted/completed/done status; archived alone does not mean completed.','complete':True,'endpoint':'GET /projects','raw_project_states':raw,'source_rows':len(raw)}
else:
 cursor=None;seen={};pages=[]
 while True:
  path='/data/tables/spend/rows?limit=200'+('&cursor='+urllib.parse.quote(cursor,safe='') if cursor else '')
  data=get(path)
  if data.get('timed_out'):raise RuntimeError('Timed-out page: total unknown; do not publish a total.')
  for e in data['rows']:
   r=e['row'];seen[e['id']]={k:r.get(k) for k in ['tokens_in','tokens_out','ts','category','harness']}
  pages.append({k:data.get(k) for k in ['total','query_ms','next_cursor','timed_out']})
  cursor=data.get('next_cursor')
  if not cursor:break
 inputs=sum(r.get('tokens_in') or 0 for r in seen.values());outputs=sum(r.get('tokens_out') or 0 for r in seen.values())
 result={'metric':'Total tokens burnt','value':inputs+outputs,'unit':'tokens','definition':'Sum of tokens_in + tokens_out for each unique spend record; includes agent, harness, workflow and compaction metering. No addition of cached tokens, agent_turn totals, run totals or session totals.','input_tokens':inputs,'output_tokens':outputs,'complete':True,'endpoint':'GET /data/tables/spend/rows?limit=200; follow next_cursor to null','source_rows':len(seen),'pages':pages,'raw_numeric_rows':seen,'earliest':min(r['ts'] for r in seen.values()),'latest':max(r['ts'] for r in seen.values())}
result['as_of_utc']=datetime.datetime.now(datetime.UTC).isoformat();print(json.dumps(result,indent=2))
