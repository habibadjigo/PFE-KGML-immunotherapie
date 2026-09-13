SIGNATURES = {
 "GEP":["CCL5","CD27","CD274","CD276","CD8A","CMKLR1","CXCL9","CXCR6","HLA-DQA1","HLA-DRB1",
        "HLA-E","IDO1","LAG3","NKG7","PDCD1LG2","PSMB10","STAT1","TIGIT"],
 "TGFb":["ACTA2","ACTG2","ADAM12","COL4A1","COL5A1","COL5A2","COL6A2","COL6A3","COL8A1","COMP",
         "FN1","GREM1","TAGLN","TGFB1","TGFBR2","VCAN","FBN1","SPARC","THBS2"],
 "CYT":["GZMA","PRF1"],"CD8":["CD8A","CD8B","GZMA","GZMB","GZMK","IFNG","EOMES","TBX21"],
 "Treg":["FOXP3","IL2RA","CTLA4","IKZF2","TNFRSF18","TNFRSF4"]}
SIG_SIGNS = {"GEP":1,"CD8":1,"CYT":1,"TGFb":-1,"Treg":0}; SN = list(SIGNATURES)

class SigNet(nn.Module):
    def __init__(s_, mask, signs):
        super().__init__()
        s_.register_buffer("mask", torch.tensor(mask)); s_.register_buffer("signs", torch.tensor(signs))
        s_.gw = nn.Parameter(torch.randn(*mask.shape)*.05)
        s_.ow = nn.Parameter(torch.zeros(mask.shape[1])); s_.b = nn.Parameter(torch.zeros(1))
    def eff(s_):
        sp = nn.functional.softplus(s_.ow)
        return torch.where(s_.signs > 0, sp, torch.where(s_.signs < 0, -sp, s_.ow))
    def forward(s_, x): return (torch.tanh(x @ (s_.gw*s_.mask))*s_.eff()).sum(1) + s_.b

class DenseN(nn.Module):
    def __init__(s_, ni, nh):
        super().__init__(); s_.l1 = nn.Linear(ni, nh); s_.l2 = nn.Linear(nh, 1)
    def forward(s_, x): return s_.l2(torch.tanh(s_.l1(x))).squeeze(1)

class TorchClf:
    """SignatureNet si le panel contient les signatures, sinon reseau dense de meme taille."""
    def __init__(self, seed=SEED): self.seed = seed
    def get_params(self, deep=True): return {"seed": self.seed}
    def set_params(self, **p):
        for k_, v in p.items(): setattr(self, k_, v)
        return self
    def fit(self, X, yy):
        torch.manual_seed(self.seed)
        cols = list(X.columns); Xv = X.to_numpy(dtype=float)
        self.sc_ = StandardScaler().fit(Xv)
        Z = torch.tensor(self.sc_.transform(Xv), dtype=torch.float32)
        yt = torch.tensor(np.asarray(yy, dtype=float), dtype=torch.float32)
        M = np.zeros((len(cols), len(SN)), dtype=np.float32)
        for j, s in enumerate(SN):
            for g in SIGNATURES[s]:
                if g in cols: M[cols.index(g), j] = 1.0
        # le masque n'a de sens que si l'entree est bien le panel de signatures :
        # sinon on utilise un reseau dense de meme taille (comparaison equitable)
        self.masked_ = float((M.sum(axis=1) > 0).mean()) >= 0.5
        self.m_ = (SigNet(M, np.array([SIG_SIGNS[s] for s in SN], dtype=np.float32))
                   if self.masked_ else DenseN(Xv.shape[1], len(SN)))
        pw = torch.tensor([(yt == 0).sum()/max(float((yt == 1).sum()), 1.0)], dtype=torch.float32)
        lf = nn.BCEWithLogitsLoss(pos_weight=pw)
        opt = torch.optim.Adam(self.m_.parameters(), lr=.02, weight_decay=1e-2)
        for _ in range(400):
            opt.zero_grad(); lf(self.m_(Z), yt).backward(); opt.step()
        self.m_.eval(); return self
    def predict_proba(self, X):
        Z = torch.tensor(self.sc_.transform(X.to_numpy(dtype=float)), dtype=torch.float32)
        with torch.no_grad(): p = torch.sigmoid(self.m_(Z)).numpy()
        return np.column_stack([1-p, p])

