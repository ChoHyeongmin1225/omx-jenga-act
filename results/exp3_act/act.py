"""ACT (Action Chunking with Transformers, Zhao et al. 2023) — 순수 PyTorch 최소 구현.

LeRobot을 Jetson에 설치하면 torch를 덮어쓸 위험이 있어 직접 구현했다. 구조와 기본 하이퍼파라미터는 LeRobot ACTConfig 기본값을 따른다.
  - 비전: ResNet18 (ImageNet 가중치, BatchNorm 고정) → 1x1 conv → 2D sine 위치 임베딩
  - CVAE 인코더(학습 때만): [CLS, 상태, 행동 시퀀스] → 잠재 z (32차원). 추론 때는 z = 0
  - 트랜스포머 인코더 4층: [z, 상태, 이미지 토큰들]
  - 트랜스포머 디코더 1층: chunk 개의 학습된 query → 행동 chunk (K x 5)
  - 손실: 마스크된 L1 + kl_weight * KL
입력: 손목 카메라 1장 (320x240으로 축소) + 관절 5개 [rad]. 출력: 다음 K 스텝의 명령 관절 4 + 그리퍼 목표 [rad].

학습:  python3 act.py train --data ~/omx_jenga/data/raw_act --out ~/omx_jenga/models/act_v1 --steps 30000
"""
import os, sys, glob, json, math, time, argparse
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F

IMG_W, IMG_H = 320, 240
SHIFT = 1  # 평행이동 증강 [px @320]. 고정 카메라에서는 화면 속 절대 위치가 곧 블록 위치라 크게 주면 안 됨. 수집 중 카메라가 최대 ~2px@640 서서히 움직인 것만 덮음
SKIP = 6   # 에피소드 첫 프레임들은 카메라 버퍼에 남은 이전 장면(p 누른 순간)이라 학습에서 제외
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
R18 = os.path.expanduser('~/omx_jenga/models/resnet18-f37072fd.pth')   # torchvision 공식 ImageNet 가중치 (sha256 접두 f37072fd 확인)

# ---------------- ResNet18 (torchvision 없이) ----------------
class FrozenBN(nn.Module):
    def __init__(self, n):
        super().__init__()
        for k, v in (('weight', torch.ones(n)), ('bias', torch.zeros(n)), ('running_mean', torch.zeros(n)), ('running_var', torch.ones(n))):
            self.register_buffer(k, v)
    def forward(self, x):
        scale = self.weight * (self.running_var + 1e-5).rsqrt(); bias = self.bias - self.running_mean * scale
        return x * scale.view(1, -1, 1, 1) + bias.view(1, -1, 1, 1)

class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.bn1 = FrozenBN(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.bn2 = FrozenBN(cout)
        self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), FrozenBN(cout)) if stride != 1 or cin != cout else None
    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x))); y = self.bn2(self.conv2(y))
        return F.relu(y + (x if self.downsample is None else self.downsample(x)))

class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False); self.bn1 = FrozenBN(64)
        cfg = [(64, 64, 1), (64, 128, 2), (128, 256, 2), (256, 512, 2)]
        for li, (cin, cout, s) in enumerate(cfg, 1):
            setattr(self, f'layer{li}', nn.Sequential(Block(cin, cout, s), Block(cout, cout, 1)))
    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 3, 2, 1)
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))
    def load_imagenet(self):
        sd = torch.load(R18, map_location='cpu', weights_only=True)
        missing, unexpected = self.load_state_dict({k: v for k, v in sd.items() if not k.startswith('fc.') and 'num_batches_tracked' not in k}, strict=False)
        assert not missing, missing

def sine_2d(h, w, dim):
    """DETR 방식 2D sine 위치 임베딩 → (h*w, dim)."""
    d = dim // 2; t = 10000 ** (2 * (torch.arange(d) // 2) / d)
    y = (torch.arange(h, dtype=torch.float32) + 1) / h * 2 * math.pi; x = (torch.arange(w, dtype=torch.float32) + 1) / w * 2 * math.pi
    py = y[:, None] / t; px = x[:, None] / t
    py = torch.stack([py[:, 0::2].sin(), py[:, 1::2].cos()], 2).flatten(1); px = torch.stack([px[:, 0::2].sin(), px[:, 1::2].cos()], 2).flatten(1)
    return torch.cat([py[:, None, :].expand(h, w, d), px[None, :, :].expand(h, w, d)], 2).reshape(h * w, dim)

def sine_1d(n, dim):
    pos = torch.arange(n, dtype=torch.float32)[:, None]; div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(n, dim); pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div); return pe

# ---------------- ACT ----------------
class ACT(nn.Module):
    def __init__(self, state_dim=5, act_dim=5, chunk=100, dim=512, heads=8, ff=3200, enc_layers=4, dec_layers=1,
                 vae_layers=4, latent=32, dropout=0.1):
        super().__init__()
        self.chunk, self.latent = chunk, latent
        L = lambda: nn.TransformerEncoderLayer(dim, heads, ff, dropout, batch_first=True)
        # CVAE 인코더
        self.vae_cls = nn.Embedding(1, dim); self.vae_state = nn.Linear(state_dim, dim); self.vae_act = nn.Linear(act_dim, dim)
        self.vae_enc = nn.TransformerEncoder(L(), vae_layers); self.vae_out = nn.Linear(dim, 2 * latent)
        self.register_buffer('vae_pos', sine_1d(chunk + 2, dim))
        # 관측 인코더
        self.backbone = ResNet18(); self.proj = nn.Conv2d(512, dim, 1)
        self.state_in = nn.Linear(state_dim, dim); self.latent_in = nn.Linear(latent, dim); self.tok_pos = nn.Embedding(2, dim)
        self.enc = nn.TransformerEncoder(L(), enc_layers)
        self.queries = nn.Embedding(chunk, dim)
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(dim, heads, ff, dropout, batch_first=True), dec_layers)
        self.head = nn.Linear(dim, act_dim)
        fh, fw = math.ceil(IMG_H / 32), math.ceil(IMG_W / 32)
        self.register_buffer('img_pos', sine_2d(fh, fw, dim))

    def forward(self, img, state, actions=None, pad=None):
        """img (B,3,H,W) 정규화됨, state (B,5) 정규화됨, actions (B,K,5) 정규화됨(학습 때만), pad (B,K) bool."""
        B = img.shape[0]
        if actions is not None:
            x = torch.cat([self.vae_cls.weight.expand(B, 1, -1), self.vae_state(state)[:, None], self.vae_act(actions)], 1) + self.vae_pos
            mask = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=img.device), pad], 1)
            h = self.vae_enc(x, src_key_padding_mask=mask)[:, 0]
            mu, logvar = self.vae_out(h).chunk(2, -1)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        else:
            mu = logvar = None; z = torch.zeros(B, self.latent, device=img.device)
        f = self.proj(self.backbone(img)).flatten(2).transpose(1, 2) + self.img_pos           # (B, hw, dim)
        toks = torch.stack([self.latent_in(z), self.state_in(state)], 1) + self.tok_pos.weight
        mem = self.enc(torch.cat([toks, f], 1))
        out = self.dec(self.queries.weight.expand(B, -1, -1), mem)
        return self.head(out), mu, logvar

# ---------------- 데이터 ----------------
def load_episodes(data_dirs, only_success=True):
    eps = []
    for d in data_dirs:
        ok = None
        csvs = glob.glob(os.path.join(os.path.dirname(d.rstrip('/')), 'trials_' + os.path.basename(d.rstrip('/')).replace('raw_', '') + '.csv'))
        if only_success and csvs:
            import csv
            ok = {r['episode'] for r in csv.DictReader(open(csvs[0])) if r['result'] == 'success'}
        for f in sorted(glob.glob(os.path.join(d, 'ep_*.npz'))):
            if ok is not None and os.path.basename(f) not in ok: continue
            z = np.load(f, allow_pickle=True)
            eps.append(dict(file=f, q=z['q'].astype(np.float32), action=z['action'].astype(np.float32), jpg=list(z['jpg'])))
    return eps

def prep_img(bgr, shift=0):
    im = cv2.resize(bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    if shift:   # 무작위 평행이동 (가장자리 복제)
        dx, dy = np.random.randint(-shift, shift + 1, 2)
        im = cv2.warpAffine(im, np.float32([[1, 0, dx], [0, 1, dy]]), (IMG_W, IMG_H), borderMode=cv2.BORDER_REPLICATE)
    t = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
    return (t - MEAN) / STD

class EpisodeData(torch.utils.data.Dataset):
    def __init__(self, eps, stats, chunk, n_per_epoch=20000, aug=True):
        self.eps, self.st, self.K, self.n, self.aug = eps, stats, chunk, n_per_epoch, aug
        self.w = np.array([len(e['q']) for e in eps], dtype=np.float64); self.w /= self.w.sum()
    def __len__(self): return self.n
    def __getitem__(self, _):
        e = self.eps[np.random.choice(len(self.eps), p=self.w)]; T = len(e['q']); t = np.random.randint(SKIP, T)
        img = cv2.imdecode(np.frombuffer(e['jpg'][t], np.uint8), cv2.IMREAD_COLOR)
        if self.aug:   # 밝기·대비 약간
            img = np.clip(img.astype(np.float32) * np.random.uniform(0.85, 1.15) + np.random.uniform(-15, 15), 0, 255).astype(np.uint8)
        a = e['action'][t:t + self.K]; pad = np.zeros(self.K, bool)
        if len(a) < self.K: pad[len(a):] = True; a = np.concatenate([a, np.repeat(a[-1:], self.K - len(a), 0)])
        s = (e['q'][t] - self.st['q_mean']) / self.st['q_std']; a = (a - self.st['a_mean']) / self.st['a_std']
        return prep_img(img, SHIFT if self.aug else 0), torch.from_numpy(s), torch.from_numpy(a), torch.from_numpy(pad)

def compute_stats(eps):
    Q = np.concatenate([e['q'] for e in eps]); A = np.concatenate([e['action'] for e in eps])
    return dict(q_mean=Q.mean(0), q_std=np.maximum(Q.std(0), 1e-2), a_mean=A.mean(0), a_std=np.maximum(A.std(0), 1e-2))

# ---------------- 학습 ----------------
def train(args):
    torch.manual_seed(0); np.random.seed(0)
    eps = load_episodes(args.data)
    assert eps, "에피소드 없음"
    rng = np.random.default_rng(0); idx = rng.permutation(len(eps)); n_val = max(1, len(eps) // 10)
    val_eps = [eps[i] for i in idx[:n_val]]; tr_eps = [eps[i] for i in idx[n_val:]]
    st = compute_stats(tr_eps)
    os.makedirs(args.out, exist_ok=True)
    cfg = dict(chunk=args.chunk, kl_weight=args.kl, lr=args.lr, batch=args.batch, steps=args.steps, data=args.data,
               train_eps=[e['file'] for e in tr_eps], val_eps=[e['file'] for e in val_eps], img=[IMG_W, IMG_H])
    json.dump(cfg, open(os.path.join(args.out, 'config.json'), 'w'), indent=1)
    np.savez(os.path.join(args.out, 'stats.npz'), **st)
    print(f"[act] train {len(tr_eps)} eps ({sum(len(e['q']) for e in tr_eps)} frames), val {len(val_eps)} eps", flush=True)

    dev = 'cuda'
    model = ACT(chunk=args.chunk).to(dev); model.backbone.load_imagenet(); model.to(dev)
    bb = [p for n, p in model.named_parameters() if n.startswith('backbone.')]; rest = [p for n, p in model.named_parameters() if not n.startswith('backbone.')]
    opt = torch.optim.AdamW([{'params': rest, 'lr': args.lr}, {'params': bb, 'lr': args.lr}], weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(EpisodeData(tr_eps, st, args.chunk, args.steps * args.batch), batch_size=args.batch, num_workers=4, persistent_workers=True)
    vdl = torch.utils.data.DataLoader(EpisodeData(val_eps, st, args.chunk, 400, aug=False), batch_size=args.batch, num_workers=2)
    log = open(os.path.join(args.out, 'log.csv'), 'a'); log.write("step,time_s,l1,kl,val_l1\n")
    t0 = time.time(); model.train()
    for step, (img, s, a, pad) in enumerate(dl, 1):
        img, s, a, pad = img.to(dev, non_blocking=True), s.to(dev), a.to(dev), pad.to(dev)
        pred, mu, logvar = model(img, s, a, pad)
        l1 = (F.l1_loss(pred, a, reduction='none') * ~pad[..., None]).mean()
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean()
        loss = l1 + args.kl * kl
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step()
        if step % 100 == 0 or step == 1:
            v = ''
            if step % 1000 == 0 or step == args.steps:
                model.eval(); vl = []
                with torch.no_grad():
                    for img_, s_, a_, pad_ in vdl:
                        p_, _, _ = model(img_.to(dev), s_.to(dev))
                        vl.append(((p_ - a_.to(dev)).abs() * ~pad_.to(dev)[..., None]).mean().item())
                v = f"{np.mean(vl):.4f}"; model.train()
            el = time.time() - t0
            print(f"[act] step {step}/{args.steps} l1 {l1.item():.4f} kl {kl.item():.4f} val {v or '-'}  {el/60:.1f}min ({step/el:.1f} it/s)", flush=True)
            log.write(f"{step},{el:.0f},{l1.item():.5f},{kl.item():.5f},{v}\n"); log.flush()
        if step % 5000 == 0 or step == args.steps:
            torch.save(model.state_dict(), os.path.join(args.out, 'model.pt'))
        if step >= args.steps: break
    print("[act] 끝", flush=True)

# ---------------- 추론 ----------------
class Policy:
    """policy = Policy(dir); a = policy.act(bgr_frame, q5) → 이번 스텝 행동 (5,) [rad]. 시간 앙상블(ACT 논문, k=0.01)."""
    def __init__(self, d, k=0.01, dev='cuda'):
        cfg = json.load(open(os.path.join(d, 'config.json'))); st = np.load(os.path.join(d, 'stats.npz'))
        self.st = {k_: st[k_] for k_ in st.files}; self.K = cfg['chunk']; self.k = k; self.dev = dev
        self.m = ACT(chunk=self.K).to(dev); self.m.load_state_dict(torch.load(os.path.join(d, 'model.pt'), map_location=dev, weights_only=True)); self.m.eval()
        self.reset()
    def reset(self): self.hist = []; self.t = 0
    @torch.no_grad()
    def chunk(self, bgr, q):
        img = prep_img(bgr)[None].to(self.dev); s = torch.from_numpy(((q - self.st['q_mean']) / self.st['q_std']).astype(np.float32))[None].to(self.dev)
        p, _, _ = self.m(img, s); return p[0].cpu().numpy() * self.st['a_std'] + self.st['a_mean']
    def act(self, bgr, q):
        self.hist.append((self.t, self.chunk(bgr, q)))
        self.hist = [(t0, c) for t0, c in self.hist if self.t - t0 < self.K]
        preds = np.array([c[self.t - t0] for t0, c in self.hist]); w = np.exp(-self.k * np.arange(len(preds)))   # 오래된 예측일수록 가중치 큼 (논문 방식)
        self.t += 1; return (preds * w[:, None]).sum(0) / w.sum()

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['train'])
    ap.add_argument('--data', nargs='+', default=[os.path.expanduser('~/omx_jenga/data/raw_act')])
    ap.add_argument('--out', default=os.path.expanduser('~/omx_jenga/models/act_v1'))
    ap.add_argument('--steps', type=int, default=30000); ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--chunk', type=int, default=100); ap.add_argument('--lr', type=float, default=1e-5); ap.add_argument('--kl', type=float, default=10.0)
    train(ap.parse_args())
