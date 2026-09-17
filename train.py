import json
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from collections import Counter

# -----------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------
SEED = 42
VAL_FRACTION = 0.15
BATCH_SIZE = 16
HIDDEN_DIM = 128
EPOCHS = 40
LR = 1e-3

# How much to correct for class imbalance, from 0.0 to 1.0:
#   0.0 = no correction at all (pure frequency-based, matches original script —
#         popular/meta species dominate, which is often what you WANT here,
#         since "popular" and "strong in the meta" are highly correlated)
#   1.0 = full inverse-frequency weighting (every species treated as equally
#         important regardless of real-world usage — pushes recommendations
#         toward rare/niche picks and lowers confidence, since it fights the
#         actual popularity signal in the data)
# 0.3-0.5 is a reasonable middle ground: down-weights extreme outliers
# (a handful of mons appearing in nearly every team) without erasing the
# meta signal entirely.
WEIGHT_ALPHA = 0.3

# Early stopping won't trigger before this many epochs, so the model has
# enough time to converge before val_loss noise (amplified by weighting)
# can end training prematurely.
MIN_EPOCHS_BEFORE_STOPPING = 15
PATIENCE = 8

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# -----------------------------------------------------------------------
# 1. Load Data & Build Vocabulary
# -----------------------------------------------------------------------
with open('vgc_teams_detailed.json', 'r') as f:
    teams = json.load(f)

all_species = sorted(list(set(mon['species'] for team in teams for mon in team if 'species' in mon)))
species2idx = {s: i for i, s in enumerate(all_species)}
idx2species = {i: s for i, s in enumerate(all_species)}
num_species = len(all_species)

# -----------------------------------------------------------------------
# 2. Build Knowledge Base (unchanged — used for inference-time lookups, not training)
# -----------------------------------------------------------------------
build_knowledge_base = {}
for team in teams:
    for mon in team:
        species = mon.get('species')
        if not species:
            continue

        if species not in build_knowledge_base:
            build_knowledge_base[species] = {
                'items': Counter(),
                'tera_types': Counter(),
                'moves': Counter(),
                'abilities': Counter()
            }

        if mon.get('item'):
            build_knowledge_base[species]['items'][mon['item']] += 1
        if mon.get('tera_type'):
            build_knowledge_base[species]['tera_types'][mon['tera_type']] += 1
        if mon.get('ability'):
            build_knowledge_base[species]['abilities'][mon['ability']] += 1
        for move in mon.get('moves', []):
            if move:
                build_knowledge_base[species]['moves'][move] += 1

knowledge_base_serializable = {
    species: {
        'items': dict(data['items']),
        'tera_types': dict(data['tera_types']),
        'moves': dict(data['moves']),
        'abilities': dict(data['abilities'])
    }
    for species, data in build_knowledge_base.items()
}

# -----------------------------------------------------------------------
# 3. Team-level train/val split
#    (Splitting BEFORE expanding into leave-one-out examples prevents
#    near-duplicate examples from the same team leaking across splits.)
# -----------------------------------------------------------------------
valid_teams = [team for team in teams if len([m for m in team if 'species' in m]) >= 2]
random.shuffle(valid_teams)

n_val = max(1, int(len(valid_teams) * VAL_FRACTION))
val_teams = valid_teams[:n_val]
train_teams = valid_teams[n_val:]

print(f"Teams: {len(valid_teams)} total -> {len(train_teams)} train / {len(val_teams)} val")


def expand_teams(team_list):
    """Leave-one-out expansion: mask each mon in turn, predict it from the rest."""
    X, Y = [], []
    for team in team_list:
        species_ids = [species2idx[mon['species']] for mon in team if 'species' in mon]

        team_vector = np.zeros(num_species, dtype=np.float32)
        for idx in species_ids:
            team_vector[idx] = 1.0

        for target_idx in species_ids:
            input_vector = team_vector.copy()
            input_vector[target_idx] = 0.0
            X.append(input_vector)
            Y.append(target_idx)
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.int64)


X_train, Y_train = expand_teams(train_teams)
X_val, Y_val = expand_teams(val_teams)

X_train_tensor = torch.from_numpy(X_train)
Y_train_tensor = torch.from_numpy(Y_train)
X_val_tensor = torch.from_numpy(X_val)
Y_val_tensor = torch.from_numpy(Y_val)


class TeamDataset(Dataset):
    def __init__(self, X, Y):
        self.X, self.Y = X, Y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


# drop_last=True avoids a size-1 final batch, which would crash BatchNorm1d in train mode
train_loader = DataLoader(TeamDataset(X_train_tensor, Y_train_tensor),
                           batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
val_loader = DataLoader(TeamDataset(X_val_tensor, Y_val_tensor),
                         batch_size=BATCH_SIZE, shuffle=False)

# -----------------------------------------------------------------------
# 4. Class weights (partial inverse frequency, computed on TRAIN split only)
#
#    weight = count^(-WEIGHT_ALPHA), then renormalized to average ~1.
#    At WEIGHT_ALPHA=0 every weight is 1 (no correction, matches original
#    unweighted behavior). At WEIGHT_ALPHA=1 this is full inverse frequency.
# -----------------------------------------------------------------------
train_class_counts = Counter(Y_train.tolist())
weights = np.ones(num_species, dtype=np.float32)
for idx, count in train_class_counts.items():
    weights[idx] = count ** (-WEIGHT_ALPHA)
# normalize so the average weight is ~1 (keeps loss magnitude comparable to unweighted)
weights = weights * (num_species / weights.sum())
class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
print(f"Class weighting: alpha={WEIGHT_ALPHA} "
      f"(min={weights.min():.3f}, max={weights.max():.3f}, mean={weights.mean():.3f})")

# -----------------------------------------------------------------------
# 5. Define Model
# -----------------------------------------------------------------------
class VGCRecommender(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(VGCRecommender, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x):
        return self.net(x)


model = VGCRecommender(input_dim=num_species, hidden_dim=HIDDEN_DIM, output_dim=num_species).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)


def evaluate(loader):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            total_loss += loss.item() * batch_x.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_x.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


# -----------------------------------------------------------------------
# 6. Training loop with logging, validation, and early stopping
# -----------------------------------------------------------------------
best_val_loss = float('inf')
best_state = None
epochs_without_improvement = 0

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    running_count = 0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * batch_x.size(0)
        running_count += batch_x.size(0)

    train_loss = running_loss / max(running_count, 1)
    val_loss, val_acc = evaluate(val_loader)
    scheduler.step(val_loss)

    print(f"epoch {epoch+1:02d}/{EPOCHS} | train_loss {train_loss:.4f} | "
          f"val_loss {val_loss:.4f} | val_acc {val_acc:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1
        if epoch + 1 >= MIN_EPOCHS_BEFORE_STOPPING and epochs_without_improvement >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1} (no val improvement for {PATIENCE} epochs)")
            break

# restore best checkpoint seen during training
if best_state is not None:
    model.load_state_dict(best_state)

final_val_loss, final_val_acc = evaluate(val_loader)
print(f"Best model: val_loss {final_val_loss:.4f} | val_acc {final_val_acc:.4f}")

# -----------------------------------------------------------------------
# 7. Export Everything Required for Inference
# -----------------------------------------------------------------------
checkpoint = {
    'model_state_dict': model.state_dict(),
    'species2idx': species2idx,
    'idx2species': idx2species,
    'num_species': num_species,
    'knowledge_base': knowledge_base_serializable,
    'val_loss': final_val_loss,
    'val_acc': final_val_acc,
}
torch.save(checkpoint, 'vgc_recommender.pt')
print("Model training complete. Checkpoint saved to 'vgc_recommender.pt'.")