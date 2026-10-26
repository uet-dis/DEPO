# The DIPE encoder and the training head, with the encoders of the ablation study.
import numpy as np
import torch
from torch import nn

# `dipe` (directional profiles, separate source and destination projections) is the full encoder; the other eight
# are the ablation encoders. flow-only-matched has DIPE's layers and parameter count, both endpoint branches reading
# the flow attributes instead of the profiles.
ENCODERS = ("dipe", "flow-only", "undirected-shared", "source-only", "destination-only", "no-self-exclusion",
            "directional-shared", "undirected-separate", "flow-only-matched")


class Encoder(nn.Module):
    def __init__(self, n_features, name="dipe", model=None):
        super().__init__()
        if name not in ENCODERS:
            raise ValueError(f"Unknown encoder {name!r}; choose from {', '.join(ENCODERS)}")
        model = model or {}
        self.name = name
        self.undirected = name in ("undirected-shared", "undirected-separate")
        self.leave_one_out = name not in ("flow-only", "no-self-exclusion", "flow-only-matched")
        self.use_src = name != "destination-only"
        self.use_dst = name != "source-only"
        self.shared = name in ("undirected-shared", "directional-shared")
        # Creation order fc_in, fc_out, fc_edge fixes the random stream of the initialization.
        if name != "flow-only":
            if self.use_dst and not self.shared:
                self.fc_in = nn.Linear(n_features, n_features)
            if self.use_src or self.shared:
                self.fc_out = nn.Linear(n_features, n_features)
        branches = 0 if name == "flow-only" else int(self.use_src) + int(self.use_dst)
        self.fc_edge = nn.Linear((branches + 1) * n_features, model.get("embedding_dim", 64))
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(model.get("encoder_dropout", 0.))
        layers = [getattr(self, n) for n in ("fc_in", "fc_out") if hasattr(self, n)]
        for layer in layers + [self.fc_edge]:
            nn.init.xavier_normal_(layer.weight, gain=nn.init.calculate_gain("relu"))
            nn.init.zeros_(layer.bias)

    def forward(self, mean_in, mean_out, edge, x, degrees=None, leave_one_out=False):
        if self.name == "flow-only":
            return self.dropout(self.fc_edge(x))
        src, dst = edge[0], edge[1]
        src_profile, dst_profile = mean_out[src], mean_in[dst]
        if self.name == "flow-only-matched":
            src_profile = dst_profile = x
        elif leave_one_out:
            # Self-exclusion: training and bank edges drop their own contribution. A self-loop is
            # counted twice in the undirected profile, so it is removed twice.
            count = torch.where(src == dst, 2, 1) if self.undirected else 1
            src_profile = leave_one_out_mean(mean_out, degrees[1], src, x, count)
            dst_profile = leave_one_out_mean(mean_in, degrees[0], dst, x, count)
        parts = []
        if self.use_src:
            parts.append(self.relu(self.fc_out(src_profile)))
        parts.append(x)
        if self.use_dst:
            projection = self.fc_out if self.shared else self.fc_in
            parts.append(self.relu(projection(dst_profile)))
        return self.dropout(self.fc_edge(torch.cat(parts, dim=1)))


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


def training_profiles(graph, device="cpu", undirected=False):
    # Directional profiles: exact incoming/outgoing means over training edges, summed on CPU in edge order.
    edge, x, n = graph["edge_index"].cpu(), graph["edge_attr"].cpu().float(), graph["num_nodes"]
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
    chunks = []
    for start in range(0, len(indices), batch_size):
        idx = indices[start:start + batch_size]
        edge = graph["edge_index"][:, idx].to(device)
        x = graph["edge_attr"][idx].to(device).float()
        z = encoder(*means, edge, x, degrees if self_exclusion else None, self_exclusion)
        chunks.append(z.cpu())
    return torch.cat(chunks).numpy() if chunks else np.empty((0, encoder.fc_edge.out_features), np.float32)


@torch.no_grad()
def head_logits(head, z, batch_size, device="cpu"):
    chunks = [head(torch.from_numpy(z[i:i + batch_size]).to(device)).cpu() for i in range(0, len(z), batch_size)]
    return torch.cat(chunks).numpy()
