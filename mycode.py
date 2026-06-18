import argparse
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score
import copy

# ==========================================
# 1. 基礎設定與常數
# ==========================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# 保留具有戰術壓力意義的 scoreDiff
FEATURES = [
    "gamePlayerId", "gamePlayerOtherId", 
    "sex", "handId", "strengthId", "spinId", "pointId", 
    "actionId", "positionId", "strikeId", "strikeNumber", "scoreDiff"
]
PAD_TOKEN = 0

MIRROR_DICT = {
    1: 3, 2: 2, 3: 1,
    4: 6, 5: 5, 6: 4,
    7: 9, 8: 8, 9: 7,
}

# ==========================================
# 2. 自動反推左撇子與落點校正
# ==========================================
def infer_left_handed_players(df):
    print("正在透過發球數據反推左手持拍球員...")
    serve_df = df[(df['strikeNumber'] == 1) & (df['handId'] == 1)]
    player_pos = serve_df.groupby('gamePlayerId')['positionId'].apply(
        lambda x: x.mode().iloc[0] if not x.empty else None
    ).dropna()
    
    if player_pos.empty: return []
    majority_pos = player_pos.mode().iloc[0]
    left_handed_players = player_pos[player_pos != majority_pos].index.tolist()
    print(f"反推完成！推斷出以下球員 ID 為左手持拍: {left_handed_players}")
    return left_handed_players

def normalize_point_id(df, left_handed_players):
    df_aligned = df.copy()
    is_left_handed_receiver = df_aligned['gamePlayerOtherId'].isin(left_handed_players)
    df_aligned.loc[is_left_handed_receiver, 'pointId'] = df_aligned.loc[is_left_handed_receiver, 'pointId'].apply(
        lambda x: MIRROR_DICT.get(x, x)
    )
    return df_aligned

# ==========================================
# 3. 損失函數與模型架構
# ==========================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, ignore_index=-1):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', ignore_index=self.ignore_index)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        mask = targets != self.ignore_index
        if mask.sum() > 0:
            return focal_loss[mask].mean()
        return torch.tensor(0.0, device=inputs.device)

class RallyDataset(Dataset):
    def __init__(self, X, yA, yP, yR, L):
        self.X = torch.tensor(X, dtype=torch.long)
        self.yA = torch.tensor(yA, dtype=torch.long)
        self.yP = torch.tensor(yP, dtype=torch.long)
        self.yR = torch.tensor(yR, dtype=torch.float32)
        self.L  = torch.tensor(L,  dtype=torch.long)
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, i): return self.X[i], self.yA[i], self.yP[i], self.yR[i], self.L[i]

class DenseMultiTaskLSTM(nn.Module):
    def __init__(self, num_tokens_per_feature, n_act, n_pt, emb_dim=32, hidden=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(n+1, emb_dim, padding_idx=PAD_TOKEN) for n in num_tokens_per_feature])
        self.lstm = nn.LSTM(len(num_tokens_per_feature) * emb_dim, hidden, num_layers=num_layers, 
                            batch_first=True, dropout=dropout if num_layers > 1 else 0.0, bidirectional=False)
        self.layer_norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        
        # 多任務預測頭 (不再使用 Attention，每一步都直接輸出)
        self.act_head = nn.Linear(hidden, n_act)
        self.pt_head  = nn.Linear(hidden, n_pt)
        self.rly_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1)
        )

    def forward(self, X, lengths):
        es = [emb(X[:,:,i]) for i, emb in enumerate(self.embs)]
        x = torch.cat(es, dim=-1)
        
        lengths = torch.clamp(lengths, min=1)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        o, _ = self.lstm(packed)
        o, _ = nn.utils.rnn.pad_packed_sequence(o, batch_first=True, total_length=X.size(1))
        
        o = self.drop(self.layer_norm(o))
        
        # la: [batch, seq, n_act], lp: [batch, seq, n_pt], lr: [batch, seq]
        return self.act_head(o), self.pt_head(o), self.rly_head(o).squeeze(-1)

def pad2d(a, m, pad_val=PAD_TOKEN):
    out = np.full((m, a.shape[1]), pad_val, dtype=np.int64); out[:len(a)] = a; return out
def pad1d(a, m, ignore_index=-1):
    out = np.full((m,), ignore_index, dtype=np.int64); out[:len(a)] = a; return out

# ==========================================
# 4. 主程式 (訓練與推理)
# ==========================================
def main(args):
    train = pd.read_csv(args.train).sort_values(["rally_uid", "strikeNumber"])
    test  = pd.read_csv(args.test).sort_values(["rally_uid", "strikeNumber"])
    
    # 填補缺失防呆
    for df in [train, test]:
        df['scoreSelf'] = df['scoreSelf'].fillna(0)
        df['scoreOther'] = df['scoreOther'].fillna(0)
    
    # 動態分析左右手與落點校正
    all_data = pd.concat([train, test], ignore_index=True)
    left_handed_players = infer_left_handed_players(all_data)
    train = normalize_point_id(train, left_handed_players)
    test = normalize_point_id(test, left_handed_players)

    # 特徵工程
    train["scoreDiff"] = train["scoreSelf"] - train["scoreOther"]
    test["scoreDiff"]  = test["scoreSelf"] - test["scoreOther"]
    train["strikeNumber"] = train["strikeNumber"].clip(0, 40)
    test["strikeNumber"]  = test["strikeNumber"].clip(0, 40)

    cats = {c: pd.Categorical(pd.concat([train[c], test[c]])).categories for c in FEATURES}
    
    def encode_frame(df):
        outs = []
        for col in FEATURES:
            codes = pd.Categorical(df[col], categories=cats[col]).codes + 1
            outs.append(np.asarray(codes, dtype=np.int64))
        return np.stack(outs, axis=1)

    X_list, yA_list, yP_list, yR_list, L_list = [], [], [], [], []
    for rid, g in train.groupby("rally_uid"):
        if len(g) < 2: continue
        X = encode_frame(g)[:-1] 
        yA = g["actionId"].values[1:].astype(np.int64) 
        yP = g["pointId"].values[1:].astype(np.int64)  
        X_list.append(X); yA_list.append(yA); yP_list.append(yP)
        yR_list.append(int(g["serverGetPoint"].iloc[0])); L_list.append(len(X))

    MAXLEN = max(L_list)
    X_all  = np.stack([pad2d(s, MAXLEN) for s in X_list])
    yA_all = np.stack([pad1d(s, MAXLEN) for s in yA_list])
    yP_all = np.stack([pad1d(s, MAXLEN) for s in yP_list])
    yR_all = np.array(yR_list, dtype=np.float32)
    L_all  = np.array(L_list, dtype=np.int64)

    act_classes = np.sort(train["actionId"].unique()); n_act = len(act_classes); act_id2idx = {v:i for i,v in enumerate(act_classes)}
    pt_classes  = np.sort(train["pointId"].unique());  n_pt  = len(pt_classes);  pt_id2idx  = {v:i for i,v in enumerate(pt_classes)}
    yA_all = np.vectorize(act_id2idx.get)(yA_all, -1)
    yP_all = np.vectorize(pt_id2idx.get)(yP_all, -1)

    idx = np.arange(len(X_all))
    tr_idx, va_idx = train_test_split(idx, test_size=args.val_size, random_state=SEED, stratify=(yR_all>0.5))
    
    train_ds = RallyDataset(X_all[tr_idx], yA_all[tr_idx], yP_all[tr_idx], yR_all[tr_idx], L_all[tr_idx])
    val_ds   = RallyDataset(X_all[va_idx], yA_all[va_idx], yP_all[va_idx], yR_all[va_idx], L_all[va_idx])
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=max(args.batch*2, 128), shuffle=False)

    num_tokens_per_feature = [len(cats[c]) + 1 for c in FEATURES]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = DenseMultiTaskLSTM(
        num_tokens_per_feature, n_act, n_pt, 
        emb_dim=args.emb, hidden=args.hidden, num_layers=args.layers, dropout=args.drop
    ).to(device)
    
    # 使用 Focal Loss 強制關注難以預測的邊角落點與稀有球種
    ce_action = FocalLoss(gamma=2.0, ignore_index=-1)
    ce_point  = FocalLoss(gamma=2.0, ignore_index=-1)
    bce_rally = nn.BCEWithLogitsLoss(reduction='none') # 改為 none 以便套用遮罩
    
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_score = -1.0
    best_model_weights = None

    print(f"\n🚀 開始訓練模型 (Device: {device})...")
    for ep in range(1, args.epochs+1):
        model.train()
        run_loss = 0.0
        for Xb, yAb, yPb, yRb, Lb in train_loader:
            Xb, yAb, yPb, yRb, Lb = Xb.to(device), yAb.to(device), yPb.to(device), yRb.to(device), Lb.to(device)
            opt.zero_grad()
            la, lp, lr = model(Xb, Lb)
            
            # 【關鍵優化】建立時間序列遮罩，計算每一拍的勝負 Loss
            mask = torch.arange(Xb.size(1), device=device).unsqueeze(0) < Lb.unsqueeze(1)
            mask = mask.float()
            yRb_exp = yRb.unsqueeze(1).expand_as(lr)
            
            bce_loss_matrix = bce_rally(lr, yRb_exp)
            loss_r = (bce_loss_matrix * mask).sum() / torch.clamp(mask.sum(), min=1.0)
            
            loss = 0.4 * ce_action(la.view(-1, la.size(-1)), yAb.view(-1)) + \
                   0.4 * ce_point(lp.view(-1, lp.size(-1)), yPb.view(-1)) + \
                   0.2 * loss_r
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run_loss += loss.item() * Xb.size(0)
            
        scheduler.step()

        model.eval()
        val_loss = 0.0
        allA, allAp, allP, allPp, allR, allRp = [], [], [], [], [], []
        with torch.no_grad():
            for Xb, yAb, yPb, yRb, Lb in val_loader:
                Xb, yAb, yPb, yRb, Lb = Xb.to(device), yAb.to(device), yPb.to(device), yRb.to(device), Lb.to(device)
                la, lp, lr = model(Xb, Lb)
                
                mask = torch.arange(Xb.size(1), device=device).unsqueeze(0) < Lb.unsqueeze(1)
                mask = mask.float()
                yRb_exp = yRb.unsqueeze(1).expand_as(lr)
                
                bce_loss_matrix = bce_rally(lr, yRb_exp)
                loss_r = (bce_loss_matrix * mask).sum() / torch.clamp(mask.sum(), min=1.0)
                
                loss = 0.4 * ce_action(la.view(-1, la.size(-1)), yAb.view(-1)) + \
                       0.4 * ce_point(lp.view(-1, lp.size(-1)), yPb.view(-1)) + \
                       0.2 * loss_r
                val_loss += loss.item() * Xb.size(0)

                # 收集評估指標：AUC 只看該回合的「最後一拍預測」
                for i in range(Xb.size(0)):
                    last_idx = Lb[i].item() - 1
                    allRp.append(torch.sigmoid(lr[i, last_idx]).item())
                    allR.append(yRb[i].item())
                
                yA_flat = yAb.view(-1).detach().cpu().numpy()
                yP_flat = yPb.view(-1).detach().cpu().numpy()
                a_pred = la.argmax(-1).view(-1).detach().cpu().numpy()
                p_pred = lp.argmax(-1).view(-1).detach().cpu().numpy()
                
                mA = (yA_flat != -1); mP = (yP_flat != -1)
                allA += yA_flat[mA].tolist(); allAp += a_pred[mA].tolist()
                allP += yP_flat[mP].tolist(); allPp += p_pred[mP].tolist()

        tr_loss = run_loss / len(train_loader.dataset)
        va_loss = val_loss / len(val_loader.dataset)
        
        try:
            f1A = f1_score(allA, allAp, average="macro") if len(allA) else 0.0
            f1P = f1_score(allP, allPp, average="macro") if len(allP) else 0.0
            auc = roc_auc_score(allR, allRp) if len(set(allR)) > 1 else 0.5
        except Exception: 
            f1A, f1P, auc = 0.0, 0.0, 0.5
            
        final = 0.4 * f1A + 0.4 * f1P + 0.2 * auc
        print(f"[Epoch {ep:02d}/{args.epochs}] tr_loss={tr_loss:.4f} va_loss={va_loss:.4f} | F1_act={f1A:.4f} F1_pt={f1P:.4f} AUC={auc:.4f} | Final={final:.4f}")

        if final > best_score:
            best_score = final
            best_model_weights = copy.deepcopy(model.state_dict())

    print(f"\n✨ 訓練完成！載入最佳模型權重 (Best Final Score: {best_score:.4f}) 進行預測...")
    model.load_state_dict(best_model_weights)
    model.eval()

    # ==========================
    # 推理階段 (Inference)
    # ==========================
    def pad2d_cap(a, m, pad_val=PAD_TOKEN):
        out = np.full((m, a.shape[1]), pad_val, dtype=np.int64)
        T = min(len(a), m); out[:T] = a[:T]; return out, T

    pred_rows = []
    with torch.no_grad():
        for rid, g in test.groupby("rally_uid"):
            Xg = encode_frame(g)
            Xp, T = pad2d_cap(Xg, MAXLEN)
            X_t = torch.tensor(Xp[None,...], dtype=torch.long, device=device)
            L_t = torch.tensor([max(1, T)], dtype=torch.long, device=device)
            
            la, lp, lr = model(X_t, L_t)
            last_t = L_t.item() - 1
            
            a_idx = int(torch.argmax(la[0, last_t]).item())
            p_idx = int(torch.argmax(lp[0, last_t]).item())
            # 取最後一拍（因為 test 長度可能被切斷，取它能看到的最後狀態）
            s_prob = float(torch.sigmoid(lr[0, last_t]).item())
            
            action_pred = int(act_classes[a_idx])
            point_pred = int(pt_classes[p_idx])
            
            pred_rows.append({
                "rally_uid": int(rid), 
                "serverGetPoint": s_prob, 
                "pointId": point_pred, 
                "actionId": action_pred
            })

    out = pd.DataFrame(pred_rows)
    
    if out.empty:
        print("⚠️ 警告：沒有產生任何預測結果，請確認 test_new.csv 是否有資料！")
    else:
        out['actionId'] = out['actionId'].fillna(0).astype(int)
        out['pointId'] = out['pointId'].fillna(0).astype(int)
        
        # 保留機率值並確保在 0~1 之間，精確輸出以獲得最大 AUC
        out['serverGetPoint'] = out['serverGetPoint'].fillna(0.5).astype(float).clip(0.0, 1.0)
        
        out = out.sort_values(by='rally_uid', ascending=True).reset_index(drop=True)
        out = out[['rally_uid', 'actionId', 'pointId', 'serverGetPoint']]
        out.to_csv(args.out, index=False, float_format='%.6f')
        print(f"✅ 成功生成預測檔案，儲存至: {args.out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train.csv")
    ap.add_argument("--test", default="test_new.csv")
    ap.add_argument("--out", default="submission_dense_focal.csv")
    ap.add_argument("--epochs", type=int, default=30) 
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--emb", type=int, default=32) 
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val_size", type=float, default=0.15)
    args = ap.parse_args()
    main(args)