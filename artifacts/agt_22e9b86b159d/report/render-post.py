"""Structural checks and Python Liquid preview using this site's own layouts/includes."""
from pathlib import Path
import re,json,datetime,html,urllib.parse,shutil,difflib
import yaml,markdown
from liquid import Environment,FileSystemLoader
root=Path.cwd();report=root/'artifacts/agt_22e9b86b159d/report';post=root/'_posts/2026-11-29-Meta_harness.markdown';text=post.read_text();before=report.parent.joinpath('draft_before.markdown').read_text()
fm,body=text.split('---',2)[1:];page=yaml.safe_load(fm);assert page['published'] is True;assert fm==before.split('---',2)[1];assert text.rstrip().endswith('\\- John')
assert len(re.findall(r'^```',body,re.M))%2==0
assert not re.search(r'^# ',body,re.M)
urls=re.findall(r'!\[[^\]]+\]\(([^)]+)\)',body);assert len(urls)==4
for u in urls:assert u.startswith('/assets/') and (root/u.lstrip('/')).stat().st_size>0
# Jekyll plugin-only metadata tags are omitted in this local preview; body/layout includes render.
include_dir=report/'preview-includes';include_dir.mkdir(exist_ok=True)
def compat(t):
 t=re.sub(r'{%(-?)\s*include\s+([\w.-]+)\s*(-?)%}',lambda m:'{% include "'+m[2]+'" %}',t)
 t=re.sub(r'{%-?\s*(seo|feed_meta)\s*-?%}','<!-- Jekyll plugin metadata omitted in Python preview -->',t)
 return t
for p in (root/'_includes').glob('*.html'):include_dir.joinpath(p.name).write_text(compat(p.read_text()))
env=Environment(loader=FileSystemLoader(str(include_dir)),strict_filters=True)
env.filters.update(relative_url=lambda s:str(s), cgi_escape=lambda s:urllib.parse.quote_plus(str(s)), slugize=lambda s:re.sub(r'[^a-z0-9]+','-',str(s).lower()).strip('-'), date_to_xmlschema=lambda s:s.isoformat() if hasattr(s,'isoformat') else str(s))
site=yaml.safe_load((root/'_config.yml').read_text());site['time']=datetime.datetime.now(datetime.UTC);site['minima']={};page.update(date=datetime.datetime(2026,11,29),url='/Meta_harness/',id='/Meta_harness')
content=markdown.markdown(env.from_string(body).render(site=site,page=page),extensions=['tables','fenced_code'])
# Ensure the Mermaid source is an actual single HTML comment, not visible arrow fragments.
assert '<!-- Mermaid source' in content
layout=(root/'_layouts/post.html').read_text().split('---',2)[2]
article=env.from_string(compat(layout)).render(content=content,page=page,site=site)
rendered=env.from_string(compat((root/'_layouts/default.html').read_text())).render(content=article,page=page,site=site,jekyll={'environment':'development'})
rendered=rendered.replace('/assets/main.css','/artifacts/agt_22e9b86b159d/report/site.css')
report.joinpath('rendered-post.html').write_text(rendered)
shutil.copy('/tmp/meta_site.css',report/'site.css')
report.joinpath('draft.diff').write_text(''.join(difflib.unified_diff(before.splitlines(True),text.splitlines(True),fromfile='draft_before.markdown',tofile=post.name)))
result={'path':'Python Liquid + Markdown, actual site layouts/includes and compiled site Sass','front_matter_identical':True,'published':page['published'],'signature_preserved':True,'fences_balanced':True,'inline_requests_remaining':len(re.findall(r'^# ',body,re.M)),'images':urls,'grammar_entries':len(json.loads(report.joinpath('grammar-changes.json').read_text())),'limits':'Jekyll SEO/feed metadata omitted; Disqus and MathJax network requests blocked during screenshot; no production Jekyll build.'}
report.joinpath('render-checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
