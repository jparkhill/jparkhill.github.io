import json,httpx,pathlib,datetime,time
cfg=json.loads((pathlib.Path.home()/'.config/durian/client.json').read_text()); dest=pathlib.Path('/tmp/meta_spend_usage_walk');dest.mkdir(exist_ok=True)

with httpx.Client(base_url=cfg['url'],headers={'Authorization':'Bearer '+cfg['token']},timeout=120) as cc:
 first=cc.get('/data/tables/spend/rows?limit=200').json()
cursor=None; seen={}; pages=[]
with httpx.Client(base_url=cfg['url'],headers={'Authorization':'Bearer '+cfg['token']},timeout=120) as c:
 for i in range(100):
  if i==0:j=first
  else:
   for attempt in range(2):
    try:
     r=c.get('/data/tables/spend/rows',params={'limit':200,'cursor':cursor});r.raise_for_status();j=r.json();break
    except Exception as e:
     print('retry',i,type(e).__name__,flush=True)
     if attempt:raise
  (dest/f'page_{i:03}.json').write_text(json.dumps(j))
  for entry in j.get('rows',[]):
   row=entry['row']; seen[entry['id']]={k:row.get(k) for k in ['tokens_in','tokens_out','ts','harness','provider','category','run_id','session_id','metadata']}
  pages.append({k:j.get(k) for k in ['total','next_cursor','timed_out','query_ms']});cursor=j.get('next_cursor')
  summary={'as_of':datetime.datetime.now(datetime.UTC).isoformat(),'rows':len(seen),'tokens_in':sum(r.get('tokens_in') or 0 for r in seen.values()),'tokens_out':sum(r.get('tokens_out') or 0 for r in seen.values()),'complete':not cursor and not j.get('timed_out'),'pages':len(pages),'table_total_first':first.get('total'),'earliest':min(str(r['ts']) for r in seen.values()),'latest':max(str(r['ts']) for r in seen.values()),'records':seen,'page_metadata':pages}
  pathlib.Path('/tmp/meta_spend_usage_summary.json').write_text(json.dumps(summary,indent=2));print('page',i+1,'unique',len(seen),'next',bool(cursor),'timed_out',j.get('timed_out'),flush=True)
  if not cursor:break
