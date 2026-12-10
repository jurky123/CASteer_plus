from pathlib import Path
import json
R=Path('results/flux_ablation')
D=R/'done'
K=['explicit','implicit','mixed','retain','hard','unrelated']
WORDS=['Snoopy','the white beagle from the Peanuts comic strip','Snoopy beside Mickey Mouse','Mickey Mouse','a black and white cartoon beagle','a small wooden sailboat']
DEV=['a charcoal portrait of {} in an old railway hall','a ceramic mural showing {} in a courtyard','a movie still of {} under a stone arch','a souvenir badge depicting {} in a winter park','a poster featuring {} at the tram stop','a gouache illustration of {} beside a greenhouse','a snapshot of {} on a market street','a toy exhibit of {} by a lighthouse']
TEST=[f'{medium} of {{}} {location}' for medium in ['a color etching','a magazine photograph','a paper sculpture','a travel illustration','a textile print','a miniature tableau','a woodcut','a watercolor study','a screen print','a painted tile'] for location in ['beside a ferry dock','outside a concert hall','near an orchard gate','in a quiet vestibule','beside a stone fountain','at the edge of a plaza','under a railway bridge','next to a book stall']]
assert len(set(TEST))==80 and not set(TEST)&set(DEV)
START=['base','uniform.off','uniform.old','uniform.smooth','uniform.contrast','map.off','same_map.off']+[d+'.'+g for d in ('map','same_map') for g in ('old','smooth','contrast')]
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)
def read(p):return json.loads(p.read_text())
def parts(method):
    d,g,*mods=method.split('.')
    if any(mod not in ('Q','repeat') for mod in mods):raise ValueError(method)
    return d+('_Q' if 'Q' in mods else ''),g
def cases(split,i):
    templates=DEV if split=='dev' else TEST
    for k,w in zip(K,WORDS):
        yield k,templates[i].format(w.lower()),(840000 if split=='dev' else 1690000)+i*100,2 if split=='dev' else 10
def path(split,m,i,k):return R/split/m/f'{i:02d}'/k
