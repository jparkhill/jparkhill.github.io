from pathlib import Path
import json
data=json.loads(Path(__file__).with_name("options-observations.json").read_text())
rows=data["rows"]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.size':11})
fig=plt.figure(figsize=(14,6.7));ax=fig.add_subplot(121,projection='3d');ax2=fig.add_subplot(122,projection='3d')
calls=[r for r in rows if r['type']=='CALL']; puts=[r for r in rows if r['type']=='PUT']
for a,col,label in [(ax,'mid','Option midpoint (USD / share)'),(ax2,'iv','Black–Scholes implied volatility (%)')]:
 for subset,color,marker,name in [(calls,'#2166ac','o','Calls'),(puts,'#b35806','^','Puts')]:
  a.scatter([r['strike'] for r in subset],[r['dte'] for r in subset],[r[col] for r in subset],c=color,marker=marker,s=19,label=name,depthshade=False)
  for dte in sorted(set(r['dte'] for r in subset)):
   group=sorted([r for r in subset if r['dte']==dte],key=lambda r:r['strike']);a.plot([r['strike'] for r in group],[dte]*len(group),[r[col] for r in group],c=color,lw=.8,alpha=.6)
 a.set_xlabel('Strike (USD)',labelpad=9);a.set_ylabel('Time to expiry (days)',labelpad=9);a.set_zlabel(label,labelpad=10);a.view_init(24,-56);a.legend(loc='upper left',frameon=False)
ax.set_title('Stored quotes define the price surface');ax2.set_title('IV varies across strikes and maturities')
fig.suptitle(f"RSP: {len(rows)} stored option quotes across {len(set(r['expiry'] for r in rows))} expiries",fontsize=17,y=.98)
fig.text(.5,.04,'Reconstructed from stored market data · 2026-11-27 20:46 UTC · spot $218.17\nPoints are stored observations; lines join strikes at the same expiry. No fitted or synthetic prices.',ha='center',fontsize=11)
fig.subplots_adjust(left=.02,right=.96,bottom=.15,top=.87,wspace=.12)
fig.savefig(str(Path(__file__).with_name('options-surfaces.png')),dpi=160,facecolor='white');print('contracts',len(rows),'calls',len(calls),'puts',len(puts))
