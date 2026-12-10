# The DEPO encoder and the training head, with the encoders of the ablation study.
import numpy as np
import torch
from torch import nn

# `depo` (directional profiles, separate source and destination projections) is the full encoder; the other eight
# are the ablation encoders. flow-only-matched has DEPO's layers and parameter count, both endpoint branches reading
# the flow attributes instead of the profiles.
ENCODERS = ("depo", "flow-only", "undirected-shared", "source-only", "destination-only", "no-self-exclusion",
            "directional-shared", "undirected-separate", "flow-only-matched")
# profile-dropout has DEPO's layers. While training, and for the training flows of the bank and of the label, a flow
# loses its source profile, its destination profile or both (one of the three at random) with probability
# PROFILE_DROPOUT, as an endpoint without a profile; validation and test flows keep their profiles.
VARIANTS = ("profile-dropout",)
PROFILE_DROPOUT = 0.2
# Profile statistics next to the mean, written "<encoder>+std", "<encoder>+deg" or both: std = per-feature standard
# deviation of the endpoint's flows in that role; deg = log(1 + its flows in that role) / log(1 + the largest training
# count). Both follow the mean profile: self-exclusion for training and bank flows, 0 for an unseen role, dropout.
EXTRAS = ("std", "deg")


def split_name(name):
    base, *extras = name.split("+")
    if base not in ENCODERS + VARIANTS or len(set(extras)) != len(extras) or not set(extras) <= set(EXTRAS) \
            or (extras and base in ("flow-only", "flow-only-matched")):
        raise ValueError(f"Unknown encoder {name!r}; choose from {', '.join(ENCODERS + VARIANTS)}, optionally "
                         f"followed by +std and/or +deg")
    return base, tuple(e for e in EXTRAS if e in extras)


def profile_key(name):
    # The training-profile tables an encoder reads: (undirected, squares).
    base, extras = split_name(name)
    return base in ("undirected-shared", "undirected-separate"), "std" in extras


class Encoder(nn.Module):
    def __init__(self, n_features, name="depo", model=None):
        super().__init__()
        base, self.extras = split_name(name)
        model = model or {}
        self.name, self.n_features = base, n_features
        self.squares = "std" in self.extras
        self.drop = PROFILE_DROPOUT if base == "profile-dropout" else 0.
        self.drop_seed = None                   # set by load_model: the fixed draw of the bank and label flows
        self.undirected = base in ("undirected-shared", "undirected-separate")
        self.leave_one_out = base not in ("flow-only", "no-self-exclusion", "flow-only-matched")
        self.use_src = base != "destination-only"
        self.use_dst = base != "source-only"
        self.shared = base in ("undirected-shared", "directional-shared")
        width = n_features * (2 if self.squares else 1) + ("deg" in self.extras)
        # Creation order fc_in, fc_out, fc_edge fixes the random stream of the initialization.
        if base != "flow-only":
            if self.use_dst and not self.shared:
                self.fc_in = nn.Linear(width, n_features)
            if self.use_src or self.shared:
                self.fc_out = nn.Linear(width, n_features)
        branches = 0 if base == "flow-only" else int(self.use_src) + int(self.use_dst)
        self.fc_edge = nn.Linear((branches + 1) * n_features, model.get("embedding_dim", 64))
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(model.get("encoder_dropout", 0.))
        layers = [getattr(self, n) for n in ("fc_in", "fc_out") if hasattr(self, n)]
        for layer in layers + [self.fc_edge]:
            nn.init.xavier_normal_(layer.weight, gain=nn.init.calculate_gain("relu"))
            nn.init.zeros_(layer.bias)

    def forward(self, mean_in, mean_out, edge, x, degrees=None, leave_one_out=False, drop=None):
        # drop: one uniform draw per flow (training flows of the bank and label); in training mode a fresh draw.
        if self.name == "flow-only":
            return self.dropout(self.fc_edge(x))
        src, dst = edge[0], edge[1]
        src_profile, dst_profile = mean_out[src], mean_in[dst]
        count = 0
        if self.name == "flow-only-matched":
            src_profile = dst_profile = x
        elif leave_one_out:
            # Self-exclusion: training and bank edges drop their own contribution. A self-loop is
            # counted twice in the undirected profile, so it is removed twice.
            count = torch.where(src == dst, 2, 1) if self.undirected else 1
            own = torch.cat([x, x * x], 1) if self.squares else x       # what the flow added to the tables
            src_profile = leave_one_out_mean(mean_out, degrees[1], src, own, count)
            dst_profile = leave_one_out_mean(mean_in, degrees[0], dst, own, count)
        if self.extras:
            scale = torch.log1p(torch.maximum(degrees[0].max(), degrees[1].max()))
            src_profile = self.statistics(src_profile, degrees[1][src], count, scale)
            dst_profile = self.statistics(dst_profile, degrees[0][dst], count, scale)
        if self.drop and (self.training or drop is not None):
            u = torch.rand(len(x), device=x.device) if drop is None else drop
            kind = torch.where(u < self.drop, (u / self.drop * 3).long(), -1)     # 0 source, 1 destination, 2 both
            src_profile = src_profile.masked_fill(((kind == 0) | (kind == 2)).unsqueeze(1), 0.)
            dst_profile = dst_profile.masked_fill(((kind == 1) | (kind == 2)).unsqueeze(1), 0.)
        parts = []
        if self.use_src:
            parts.append(self.relu(self.fc_out(src_profile)))
        parts.append(x)
        if self.use_dst:
            projection = self.fc_out if self.shared else self.fc_in
            parts.append(self.relu(projection(dst_profile)))
        return self.dropout(self.fc_edge(torch.cat(parts, dim=1)))

    def statistics(self, profile, degree, count, scale):
        # [E[x], E[x^2]] -> [mean, std]; + log(1 + the role's flows, own flow excluded) / log(1 + largest count).
        F = self.n_features
        parts = [profile[:, :F]]
        if self.squares:
            parts.append((profile[:, F:] - profile[:, :F] ** 2).clamp(min=0).sqrt())
        if "deg" in self.extras:
            parts.append((torch.log1p((degree - count).clamp(min=0)) / scale).unsqueeze(1))
        return torch.cat(parts, 1)


class Head(nn.Module):
    def __init__(self, num_classes, model=None):
        super().__init__()
        model = model or {}
        layers, width_in = [], model.get("embedding_dim", 64)
        for width in model.get("head_hidden", (128, 64)):
            layers += [nn.Linear(width_in, width), nn.ReLU(), nn.Dropout(model.get("head_dropout", .2))]
            width_in = width
        layers.append(nn.Linear(width_in, num_classes))
        self.net = nn.Sequential(*layers)
        for layer in self.net.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, z):
        return self.net(z)


def leave_one_out_mean(mean_table, degree_table, nodes, x, count=1):
    degree = degree_table[nodes].to(x.dtype).unsqueeze(1)
    count = torch.as_tensor(count, device=x.device, dtype=x.dtype)
    if count.ndim:
        count = count.unsqueeze(1)
    excluded = (mean_table[nodes] * degree - count * x) / (degree - count).clamp(min=1)
    return torch.where(degree > count, excluded, torch.zeros_like(x))


def training_profiles(graph, device="cpu", undirected=False, squares=False):
    # Directional profiles: exact incoming/outgoing means over training edges, summed on CPU in edge order;
    # squares: the means of [x, x^2] (the +std encoders).
    edge, x, n = graph["edge_index"].cpu(), graph["edge_attr"].cpu().float(), graph["num_nodes"]
    if squares:
        x = torch.cat([x, x * x], 1)
    totals, counts = [], []
    for nodes in (edge[1], edge[0]):
        total, count = torch.zeros(n, x.shape[1]), torch.zeros(n)
        total.index_add_(0, nodes, x)
        count.index_add_(0, nodes, torch.ones(len(nodes)))
        totals.append(total)
        counts.append(count)
    if undirected:
        mean = ((totals[0] + totals[1]) / (counts[0] + counts[1]).clamp(min=1).unsqueeze(1)).to(device)
        means = (mean, mean)
    else:
        means = tuple((t / c.clamp(min=1).unsqueeze(1)).to(device) for t, c in zip(totals, counts))
    degree_in = torch.bincount(edge[1], minlength=n).to(device=device, dtype=torch.float32)
    degree_out = torch.bincount(edge[0], minlength=n).to(device=device, dtype=torch.float32)
    if undirected:
        return means, (degree_in + degree_out, degree_in + degree_out)
    return means, (degree_in, degree_out)


# Embeddings and logits in batches

@torch.no_grad()
def embed(encoder, graph, context, batch_size, device="cpu", indices=None, self_exclusion=False):
    # Queries use the full training profiles; training and bank edges use self-exclusion.
    if indices is None:
        indices = torch.arange(len(graph["y"]))
    indices = torch.as_tensor(indices, dtype=torch.long)
    means, degrees = context
    # profile-dropout: the training flows (self-exclusion) get one draw per flow, fixed by the seed.
    draw = None
    if self_exclusion and encoder.drop and encoder.drop_seed is not None:
        draw = torch.from_numpy(np.random.default_rng(encoder.drop_seed).random(len(graph["y"]), dtype=np.float32))
    chunks = []
    for start in range(0, len(indices), batch_size):
        idx = indices[start:start + batch_size]
        edge = graph["edge_index"][:, idx].to(device)
        x = graph["edge_attr"][idx].to(device).float()
        z = encoder(*means, edge, x, degrees, self_exclusion, None if draw is None else draw[idx].to(device))
        chunks.append(z.cpu())
    return torch.cat(chunks).numpy() if chunks else np.empty((0, encoder.fc_edge.out_features), np.float32)


@torch.no_grad()
def head_logits(head, z, batch_size, device="cpu"):
    chunks = [head(torch.from_numpy(z[i:i + batch_size]).to(device)).cpu() for i in range(0, len(z), batch_size)]
    return torch.cat(chunks).numpy()
