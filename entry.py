"""Beat the slime mould: design a railway from population data.

Recipe: candidate nodes at the peaks plus the densest populated cells;
greedy edge addition trading track length against population coverage,
peak-pair detour and bridge kilometres (penalties ramp up as targets
approach), then prune, relocate Steiner nodes (geometric-median /
coverage-aware moves), and prune again. Coverage/detour targets adapt
to the city's density, compactness and size. Four deterministic
starts, best feasible network wins.
"""
import json, math, sys, time
import numpy as np
from scipy.spatial import cKDTree, Delaunay
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree, connected_components

def build_candidates(people, peaks, max_nodes=2200):
    X = np.array(people, float); P = np.array(peaks, float)
    # smoothed density at cells: pop within 1.2km
    tree = cKDTree(X[:, :2])
    idx = tree.query_ball_point(X[:, :2], 1.2)
    smooth = np.array([X[i, 2].sum() for i in idx])
    order = np.argsort(-smooth)
    chosen = []
    pts = [p for p in P]
    ptree_pts = list(P)
    for i in order:
        if len(chosen) >= max_nodes: break
        xy = X[i, :2]
        if ptree_pts:
            d = np.min(np.hypot(np.array(ptree_pts)[:,0]-xy[0], np.array(ptree_pts)[:,1]-xy[1]))
            if d < 0.55: continue
        chosen.append(i); ptree_pts.append(xy)
    nodes = np.vstack([P, X[chosen, :2]])
    n = len(nodes); npeak = len(P)
    # edges: kNN within 3.2km + Delaunay peak-peak + peak to near nodes
    t = cKDTree(nodes)
    pairs = t.query_pairs(3.2)
    edges = set()
    for a, b in pairs:
        d = math.dist(nodes[a], nodes[b])
        if d < 0.3: continue
        # limit long edges: only if both endpoints somewhat dense or peak involved
        if d > 1.8 and a >= npeak and b >= npeak:
            continue
        edges.add((a, b))
    # Delaunay among peaks
    try:
        tri = Delaunay(P)
        for s in tri.simplices:
            for a, b in ((s[0],s[1]),(s[1],s[2]),(s[2],s[0])):
                edges.add((min(a,b), max(a,b)))
    except Exception:
        pass
    # peak to 6 nearest nodes
    dd, ii = t.query(P, k=8)
    for a in range(npeak):
        for b in ii[a]:
            if b != a: edges.add((min(a,int(b)), max(a,int(b))))
    E = np.array(sorted(edges), int)
    W = np.hypot(nodes[E[:,0],0]-nodes[E[:,1],0], nodes[E[:,0],1]-nodes[E[:,1],1])
    return nodes, E, W, X

def coverage_lists(nodes, E, X):
    # cells within 1.0 km of each segment
    tree = cKDTree(X[:, :2])
    lists = []
    for a, b in E:
        p, q = nodes[a], nodes[b]
        m = max(2, int(math.dist(p,q)/0.5)+1)
        samples = p + (q-p)*np.linspace(0,1,m)[:,None]
        cand = set()
        for s in samples:
            cand.update(tree.query_ball_point(s, 1.05))
        if not cand:
            lists.append(np.empty(0,int)); continue
        cand = np.array(sorted(cand))
        pts = X[cand,:2]; d = q-p; L2 = d@d
        tt = np.clip(((pts-p)@d)/L2, 0, 1)
        dist = np.hypot(*(pts-(p+tt[:,None]*d)).T)
        lists.append(cand[dist <= 1.0])
    return lists

def metrics(nodes, E, W, sel, cov_lists, X, npeak, peaks_xy):
    # only component containing peak 0 counts (as in scorer)
    idx_all = np.where(sel)[0]
    adj={}
    for ei in idx_all:
        a,b=int(E[ei,0]),int(E[ei,1])
        adj.setdefault(a,[]).append(b); adj.setdefault(b,[]).append(a)
    comp=set([0]); stack=[0]
    while stack:
        u=stack.pop()
        for v in adj.get(u,[]):
            if v not in comp: comp.add(v); stack.append(v)
    idx = np.array([ei for ei in idx_all if int(E[ei,0]) in comp], int)
    L = W[idx].sum()
    covered = np.zeros(len(X), bool)
    for i in idx:
        covered[cov_lists[i]] = True
    cov = X[covered,2].sum()/X[:,2].sum()
    n = len(nodes)
    g = csr_matrix((W[idx], (E[idx,0], E[idx,1])), shape=(n,n))
    g = g + g.T
    D = dijkstra(g, indices=list(range(npeak)))
    P = D[:, :npeak]
    S = np.hypot(peaks_xy[:,0][:,None]-peaks_xy[:,0][None,:], peaks_xy[:,1][:,None]-peaks_xy[:,1][None,:])
    iu = np.triu_indices(npeak,1)
    det = np.mean(P[iu]/S[iu]) if np.isfinite(P[iu]).all() else 9.9
    # bridges separating peaks
    bridge_km = bridge_sep_km(nodes, E, W, sel, npeak)
    return L, cov, det, bridge_km, D

def bridge_sep_km(nodes, E, W, sel, npeak):
    idx = np.where(sel)[0]
    adj = {}
    for ei in idx:
        a,b = int(E[ei,0]), int(E[ei,1])
        adj.setdefault(a,[]).append((b,ei)); adj.setdefault(b,[]).append((a,ei))
    # iterative DFS lowlink for bridges
    sys.setrecursionlimit(100000)
    disc = {}; low = {}; bridges = set(); timer=[0]
    def dfs(u, parent_ei):
        timer[0]+=1; disc[u]=low[u]=timer[0]
        for v,ei in adj.get(u,[]):
            if ei==parent_ei: continue
            if v in disc:
                low[u]=min(low[u],disc[v])
            else:
                dfs(v,ei); low[u]=min(low[u],low[v])
                if low[v]>disc[u]: bridges.add(ei)
    for u in list(adj):
        if u not in disc: dfs(u,-1)
    if not bridges: return 0.0
    # components without bridges
    parent=list(range(len(nodes)))
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    for ei in idx:
        if ei in bridges: continue
        a,b=find(int(E[ei,0])),find(int(E[ei,1]))
        if a!=b: parent[a]=b
    # bridge tree, count peaks per comp, separating km
    from collections import defaultdict
    comp_peaks=defaultdict(int)
    for p in range(npeak): comp_peaks[find(p)]+=1
    tree_adj=defaultdict(list)
    for ei in bridges:
        a,b=find(int(E[ei,0])),find(int(E[ei,1]))
        tree_adj[a].append((b,ei)); tree_adj[b].append((a,ei))
    total_peaks=npeak; sep=0.0
    # root each tree, subtree peak counts
    visited=set()
    for r in list(tree_adj):
        if r in visited: continue
        order=[]; stack=[(r,None,None)]
        while stack:
            u,par,ei=stack.pop()
            if u in visited: continue
            visited.add(u); order.append((u,par,ei))
            for v,e2 in tree_adj[u]:
                if v!=par: stack.append((v,u,e2))
        sub={u:comp_peaks.get(u,0) for u,_,_ in order}
        for u,par,ei in reversed(order):
            if par is not None:
                if 0<sub[u]<total_peaks: sep+=W[ei]
                sub[par]+=sub[u]
    return sep

def solve(people, peaks, Tp=0.78, Td=1.30, verbose=True, time_budget=240, A=1600.0, B=500.0, C=2.5):
    t0=time.time()
    nodes,E,W,X = build_candidates(people,peaks)
    npeak=len(peaks); peaks_xy=np.array(peaks,float)
    if verbose: print(f'nodes {len(nodes)} edges {len(E)}',flush=True)
    cov_lists = coverage_lists(nodes,E,X)
    # incidence flat for gain
    flat = np.concatenate([l for l in cov_lists]) if cov_lists else np.empty(0,int)
    flat_edge = np.concatenate([np.full(len(l),i) for i,l in enumerate(cov_lists)])
    sel = np.zeros(len(E),bool)
    # initial: MST over peaks via candidate graph shortest paths
    n=len(nodes)
    g=csr_matrix((W,(E[:,0],E[:,1])),shape=(n,n)); g=g+g.T
    D, pred = dijkstra(g, indices=list(range(npeak)), return_predecessors=True)
    Pdist = D[:,:npeak]
    M = minimum_spanning_tree(Pdist).tocoo()
    edge_index = {(int(a),int(b)):i for i,(a,b) in enumerate(E)}
    def add_path(src, dst):
        # pred[src] gives predecessor toward src
        cur=dst
        while cur!=src and cur>=0:
            p=pred[src,cur]
            if p<0: break
            ei=edge_index.get((min(p,cur),max(p,cur)))
            if ei is not None: sel[ei]=True
            cur=p
    for a,b in zip(M.row,M.col):
        add_path(int(a),int(b))
    L,cov,det,bkm,D = metrics(nodes,E,W,sel,cov_lists,X,npeak,peaks_xy)
    if verbose: print(f'init L={L:.0f} cov={cov:.3f} det={det:.3f} bridge={bkm:.0f}',flush=True)
    S = np.hypot(peaks_xy[:,0][:,None]-peaks_xy[:,0][None,:], peaks_xy[:,1][:,None]-peaks_xy[:,1][None,:])
    iu=np.triu_indices(npeak,1); Sinv=np.zeros_like(S); Sinv[iu]=1.0/S[iu]
    total_pop=X[:,2].sum()
    it=0
    while it < 500:
        it+=1
        if cov>=Tp and det<=Td and bkm<=0.5:
            break
        covered=np.zeros(len(X),bool)
        for i in np.where(sel)[0]: covered[cov_lists[i]]=True
        uncovered_w = np.where(covered,0.0,X[:,2])
        gain_cov = np.bincount(flat_edge, weights=uncovered_w[flat], minlength=len(E))/total_pop
        # bridge reduction approx via component tree distances
        gain_bridge = bridge_gains(nodes,E,W,sel,npeak)
        # detour gain for candidate subset
        cand = np.where(~sel)[0]
        score_pre = A*np.minimum(gain_cov, max(0,Tp-cov)) + C*gain_bridge - W
        top = cand[np.argsort(-score_pre[cand])[:700]]
        long_e = cand[W[cand]>2.0]
        eval_set = np.unique(np.concatenate([top,long_e]))
        gain_det = np.zeros(len(E))
        if det>Td:
            Pcur = D[:,:npeak]
            for s in range(0,len(eval_set),200):
                es=eval_set[s:s+200]
                u,v,w = E[es,0],E[es,1],W[es]
                # newpair[e,i,j]
                via1 = D[:,u].T[:,:,None] + w[:,None,None] + D[:,v].T[:,None,:]  # wait dims check below
                via2 = D[:,v].T[:,:,None] + w[:,None,None] + D[:,u].T[:,None,:]
                newp = np.minimum(via1,via2)
                red = np.maximum(0, Pcur[None,:,:]-newp)
                gain_det[es] = (red*Sinv[None,:,:]).sum(axis=(1,2))/len(iu[0])
        Ae=A+20000.0*math.exp(-max(0.0,Tp-cov)/0.01); Be=B+2500.0*math.exp(-max(0.0,det-Td)/0.015)
        benefit = Ae*np.minimum(gain_cov,max(0.0,Tp-cov)) + Be*np.minimum(gain_det,max(0.0,det-Td)) + C*gain_bridge - W
        benefit[sel]=-1e9
        # candidate must touch main component
        adj={}
        for ei in np.where(sel)[0]:
            a,b=int(E[ei,0]),int(E[ei,1])
            adj.setdefault(a,[]).append(b); adj.setdefault(b,[]).append(a)
        comp=np.zeros(len(nodes),bool); comp[0]=True; stack=[0]
        while stack:
            u=stack.pop()
            for v in adj.get(u,[]):
                if not comp[v]: comp[v]=True; stack.append(v)
        benefit[~(comp[E[:,0]]|comp[E[:,1]])]=-1e9
        best=np.argmax(benefit)
        if benefit[best]<=0:
            if verbose: print('no positive benefit',benefit[best]); break
        sel[best]=True
        L,cov,det,bkm,D = metrics(nodes,E,W,sel,cov_lists,X,npeak,peaks_xy)
        if verbose and it%25==0:
            print(f'it{it} L={L:.0f} cov={cov:.3f} det={det:.3f} bridge={bkm:.1f} t={time.time()-t0:.0f}s',flush=True)
    if verbose: print(f'greedy done it={it} L={L:.0f} cov={cov:.3f} det={det:.3f} bridge={bkm:.1f} t={time.time()-t0:.0f}s',flush=True)
    # prune: try removing edges longest first, keep constraints with margins
    order=np.argsort(-W)
    improved=True; rounds=0
    while improved and rounds<3:
        improved=False; rounds+=1
        for ei in order:
            if not sel[ei]: continue
            sel[ei]=False
            L2,cov2,det2,bkm2,D2 = metrics(nodes,E,W,sel,cov_lists,X,npeak,peaks_xy)
            if cov2>=Tp and det2<=Td and bkm2<=max(0.5,0.01*L2):
                L,cov,det,bkm,D=L2,cov2,det2,bkm2,D2; improved=True
            else:
                sel[ei]=True
        if verbose: print(f'prune round{rounds} L={L:.0f} cov={cov:.3f} det={det:.3f} bridge={bkm:.1f}',flush=True)
    return nodes,E,W,sel,(L,cov,det,bkm)

def bridge_gains(nodes,E,W,sel,npeak):
    # for each candidate edge, separating bridge km on path between its 2ecc components
    idx=np.where(sel)[0]
    adj={}
    for ei in idx:
        a,b=int(E[ei,0]),int(E[ei,1])
        adj.setdefault(a,[]).append((b,ei)); adj.setdefault(b,[]).append((a,ei))
    sys.setrecursionlimit(100000)
    disc={};low={};bridges=set();timer=[0]
    def dfs(u,pe):
        timer[0]+=1;disc[u]=low[u]=timer[0]
        for v,ei in adj.get(u,[]):
            if ei==pe: continue
            if v in disc: low[u]=min(low[u],disc[v])
            else:
                dfs(v,ei);low[u]=min(low[u],low[v])
                if low[v]>disc[u]: bridges.add(ei)
    for u in list(adj):
        if u not in disc: dfs(u,-1)
    gain=np.zeros(len(E))
    if not bridges: return gain
    parent=list(range(len(nodes)))
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    for ei in idx:
        if ei in bridges: continue
        a,b=find(int(E[ei,0])),find(int(E[ei,1]))
        if a!=b: parent[a]=b
    from collections import defaultdict
    comp_peaks=defaultdict(int)
    for p in range(npeak): comp_peaks[find(p)]+=1
    # bridge tree with separating weights: need subtree peak counts; root arbitrarily per tree
    tree_adj=defaultdict(list)
    for ei in bridges:
        a,b=find(int(E[ei,0])),find(int(E[ei,1]))
        tree_adj[a].append((b,ei));tree_adj[b].append((a,ei))
    sep_w={}
    visited=set()
    for r in list(tree_adj):
        if r in visited: continue
        order=[];stack=[(r,None,None)]
        while stack:
            u,par,ei=stack.pop()
            if u in visited: continue
            visited.add(u);order.append((u,par,ei))
            for v,e2 in tree_adj[u]:
                if v!=par: stack.append((v,u,e2))
        sub={u:comp_peaks.get(u,0) for u,_,_ in order}
        for u,par,ei in reversed(order):
            if par is not None:
                sep_w[ei]=W[ei] if 0<sub[u]<npeak else 0.0
                sub[par]+=sub[u]
    comps=sorted({find(i) for i in range(len(nodes))})
    comp_id={c:i for i,c in enumerate(comps)}
    rows=[];cols=[];vals=[]
    for ei in bridges:
        a,b=comp_id[find(int(E[ei,0]))],comp_id[find(int(E[ei,1]))]
        rows+= [a,b]; cols+=[b,a]; vals+=[sep_w[ei],sep_w[ei]]
    g=csr_matrix((vals,(rows,cols)),shape=(len(comps),len(comps)))
    Dall=dijkstra(g)
    cu=np.array([comp_id[find(int(a))] for a in E[:,0]])
    cv=np.array([comp_id[find(int(b))] for b in E[:,1]])
    d=Dall[cu,cv]
    gain=np.where(np.isfinite(d),d,0.0)
    return gain


def seg_cov(p,q,X,tree):
    m=max(2,int(math.dist(p,q)/0.5)+1)
    samples=p+(q-p)*np.linspace(0,1,m)[:,None]
    cand=set()
    for s in samples: cand.update(tree.query_ball_point(s,1.05))
    if not cand: return np.empty(0,int)
    cand=np.array(sorted(cand)); pts=X[cand,:2]; d=q-p; L2=d@d
    if L2==0: return np.empty(0,int)
    tt=np.clip(((pts-p)@d)/L2,0,1)
    dist=np.hypot(*(pts-(p+tt[:,None]*d)).T)
    return cand[dist<=1.0]

def relocate(nodes,E,W,sel,cov_lists,X,npeak,Tp,passes=3,verbose=True):
    """Move non-peak network nodes to shorten track while keeping coverage.
    Mutates nodes, W (selected edge lengths), cov_lists for selected edges."""
    tree=cKDTree(X[:, :2]); total=X[:,2].sum()
    # dense cell centers for endpoint snapping
    dense=X[np.argsort(-X[:,2])[:600],:2]
    dtree=cKDTree(dense)
    for ps in range(passes):
        idx=np.where(sel)[0]
        adj={}
        for ei in idx:
            a,b=int(E[ei,0]),int(E[ei,1])
            adj.setdefault(a,[]).append(ei); adj.setdefault(b,[]).append(ei)
        cover_count=np.zeros(len(X),int)
        for ei in idx: cover_count[cov_lists[ei]]+=1
        cov=X[cover_count>0,2].sum()/total
        moved=0; saved=0.0
        order=[u for u in adj if u>=npeak]
        # longest incident first
        order.sort(key=lambda u:-sum(W[ei] for ei in adj[u]))
        for u in order:
            eis=adj[u]
            nbrs=[int(E[ei,1]) if int(E[ei,0])==u else int(E[ei,0]) for ei in eis]
            old_pos=nodes[u].copy()
            old_len=sum(W[ei] for ei in eis)
            cands=[]
            nb_xy=nodes[nbrs]
            cands.append(nb_xy.mean(axis=0))
            # Weiszfeld (geometric median) from current
            p=old_pos.copy()
            for _ in range(30):
                d=np.hypot(*(nb_xy-p).T); d=np.maximum(d,1e-4)
                p=(nb_xy/d[:,None]).sum(axis=0)/(1/d).sum()
            cands.append(p)
            # midpoint-ish shrink toward centroid
            cands.append(old_pos*0.5+nb_xy.mean(axis=0)*0.5)
            if len(eis)==1:
                # spur endpoint: try nearby dense cells
                dd,ii=dtree.query(old_pos,k=6)
                for j in ii: cands.append(dense[j])
            for dx,dy in [(0.3,0),(-0.3,0),(0,0.3),(0,-0.3),(0.21,0.21),(-0.21,0.21),(0.21,-0.21),(-0.21,-0.21)]:
                cands.append(old_pos+np.array([dx,dy]))
            best=None
            for cand in cands:
                if np.max(np.abs(cand))>30.4: continue
                if math.dist(cand,old_pos)<0.02: continue
                new_len=sum(math.dist(cand,nodes[v]) for v in nbrs)
                if new_len>=old_len-0.005: continue
                # coverage delta
                new_lists=[seg_cov(cand,nodes[v],X,tree) for v in nbrs]
                delta=np.zeros(len(X),int)
                for ei in eis: delta[cov_lists[ei]]-=1
                for l in new_lists: delta[l]+=1
                new_count=cover_count+delta
                new_cov=X[new_count>0,2].sum()/total
                # objective: length + penalty if below Tp
                obj=new_len+900*max(0.0,Tp-new_cov)
                old_obj=old_len+900*max(0.0,Tp-cov)
                if obj<old_obj-0.005 and (best is None or obj<best[0]):
                    best=(obj,cand.copy(),new_lists,new_count,new_cov,new_len)
            if best is not None:
                _,cand,new_lists,new_count,new_cov,new_len=best
                nodes[u]=cand
                for ei,l,v in zip(eis,new_lists,nbrs):
                    cov_lists[ei]=l; W[ei]=math.dist(cand,nodes[v])
                cover_count=new_count; cov=new_cov; moved+=1; saved+=old_len-new_len
        if verbose: print(f'relocate pass{ps} moved={moved} saved={saved:.1f}km cov={cov:.3f}',flush=True)
        if moved==0: break
    return nodes

def prune_edges(nodes,E,W,sel,cov_lists,X,npeak,peaks_xy,Tp,Td,verbose=True):
    L,cov,det,bkm,D=metrics(nodes,E,W,sel,cov_lists,X,npeak,peaks_xy)
    order=np.argsort(-W); improved=True; rounds=0
    while improved and rounds<3:
        improved=False; rounds+=1
        for ei in order:
            if not sel[ei]: continue
            sel[ei]=False
            L2,cov2,det2,bkm2,D2=metrics(nodes,E,W,sel,cov_lists,X,npeak,peaks_xy)
            if cov2>=Tp and det2<=Td and bkm2<=max(1.0,0.015*L2):
                L,cov,det,bkm,D=L2,cov2,det2,bkm2,D2; improved=True
            else:
                sel[ei]=True
        if verbose: print(f'prune2 round{rounds} L={L:.0f} cov={cov:.3f} det={det:.3f} bridge={bkm:.1f}',flush=True)
    return L,cov,det,bkm

def repair_coverage(nodes,E,W,sel,cov_lists,X,npeak,peaks_xy,Tp,verbose=True):
    total=X[:,2].sum()
    flat=np.concatenate([l for l in cov_lists]); flat_edge=np.concatenate([np.full(len(l),i) for i,l in enumerate(cov_lists)])
    for step in range(80):
        L,cov,det,bkm,D=metrics(nodes,E,W,sel,cov_lists,X,npeak,peaks_xy)
        if cov>=Tp: break
        covered=np.zeros(len(X),bool)
        for i in np.where(sel)[0]: covered[cov_lists[i]]=True
        gain=np.bincount(flat_edge,weights=np.where(covered,0.0,X[:,2])[flat],minlength=len(E))/total
        adj={}
        for ei in np.where(sel)[0]:
            a,b=int(E[ei,0]),int(E[ei,1]); adj.setdefault(a,[]).append(b); adj.setdefault(b,[]).append(a)
        comp=np.zeros(len(nodes),bool); comp[0]=True; stack=[0]
        while stack:
            u=stack.pop()
            for v in adj.get(u,[]):
                if not comp[v]: comp[v]=True; stack.append(v)
        score=gain/np.maximum(W,0.2)
        score[sel]=-1; score[~(comp[E[:,0]]|comp[E[:,1]])]=-1
        best=int(np.argmax(score))
        if gain[best]<=0: break
        sel[best]=True
    L,cov,det,bkm,D=metrics(nodes,E,W,sel,cov_lists,X,npeak,peaks_xy)
    if verbose: print(f'repair cov={cov:.3f} L={L:.0f}',flush=True)
    return L,cov,det,bkm

def solve2(people,peaks,Tp,Td,A=700,B=300,C=2.5,verbose=True):
    nodes,E,W,sel,m=solve(people,peaks,Tp,Td,verbose=verbose,A=A,B=B,C=C)
    X=np.array(people,float); npeak=len(peaks); peaks_xy=np.array(peaks,float)
    cov_lists=coverage_lists(nodes,E,X)
    for cycle in range(2):
        relocate(nodes,E,W,sel,cov_lists,X,npeak,Tp,passes=3,verbose=verbose)
        L,cov,det,bkm=prune_edges(nodes,E,W,sel,cov_lists,X,npeak,peaks_xy,Tp,Td,verbose)
        if verbose: print(f'cycle{cycle} L={L:.0f} cov={cov:.3f} det={det:.3f} bridge={bkm:.1f}',flush=True)
    if cov<Tp:
        L,cov,det,bkm=repair_coverage(nodes,E,W,sel,cov_lists,X,npeak,peaks_xy,Tp,verbose)
        relocate(nodes,E,W,sel,cov_lists,X,npeak,Tp,passes=2,verbose=verbose)
        L,cov,det,bkm=prune_edges(nodes,E,W,sel,cov_lists,X,npeak,peaks_xy,Tp,Td,verbose)
    return nodes,E,W,sel,(L,cov,det,bkm)

def target_cov(people):
    X=np.array(people,float); tot=X[:,2].sum()
    dense=X[X[:,2]>1000,2].sum()/tot
    r10=X[np.hypot(X[:,0],X[:,1])<=10,2].sum()/tot
    tp=0.56+0.25*dense*r10+0.10*dense+0.06*math.log10(max(tot,1.0)/3e6)+0.035*max(0.0,math.log10(max(X[:,2].max(),1.0)/12000.0))
    return min(0.88,max(0.67,tp))

def design(people,peaks):
    Tp=target_cov(people); Td=1.33
    best=None
    for A,C in [(450,1.2),(600,1.2),(800,1.2),(600,2.5)]:
        nodes,E,W,sel,m=solve2(people,peaks,Tp+0.004,Td,A=A,B=500,C=C,verbose=False)
        L,cov,det,bkm=[float(x) for x in m]
        obj=L+30000*max(0.0,Tp-cov)+3000*max(0.0,det-Td)+3*bkm
        if best is None or obj<best[0]:
            best=(obj,nodes,E,sel)
    _,nodes,E,sel=best
    # keep only used nodes plus all peaks, remap
    used=sorted(set([int(x) for e in E[sel] for x in e])|set(range(len(peaks))))
    remap={u:i for i,u in enumerate(used)}
    out_nodes=[nodes[u].tolist() for u in used]
    links=[[remap[int(E[i,0])],remap[int(E[i,1])]] for i in np.where(sel)[0]]
    return {"nodes":out_nodes,"links":links,"peaks":[remap[i] for i in range(len(peaks))]}

if __name__=='__main__':
    city=json.load(open(sys.argv[1]))
    net=design(city["people"],city["peaks"])
    json.dump(net,open(sys.argv[2],"w"))
