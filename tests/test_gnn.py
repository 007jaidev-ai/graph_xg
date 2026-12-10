"""Graph construction + GATv2 forward-pass sanity."""
import torch
from torch_geometric.loader import DataLoader

from graphxg.data.build_graphs import SHOOTER_COL, shot_to_graph
from graphxg.models.gnn import GraphXG


def _shot():
    return {
        "location": [100.0, 40.0],
        "shot_freeze_frame": [
            {"location": [118.0, 40.0], "position": {"name": "Goalkeeper"}, "teammate": False},
            {"location": [110.0, 40.0], "position": {"name": "Center Back"}, "teammate": False},
            {"location": [100.0, 30.0], "position": {"name": "Striker"}, "teammate": True},
        ],
        "goal": 0,
    }


def test_knn_graph_shapes():
    d = shot_to_graph(_shot(), "knn", k=2)
    assert d.x.shape == (4, 12)          # shooter + 3 frame players
    assert d.edge_attr.shape[1] == 3     # [dist, sin, cos]
    assert d.edge_index.shape[0] == 2
    assert torch.isfinite(d.edge_attr).all()
    assert d.u.shape == (1, 33)
    # exactly one shooter node
    assert int((d.x[:, SHOOTER_COL] == 1).sum()) == 1


def test_full_graph_edge_count():
    d = shot_to_graph(_shot(), "full", k=0)
    n = d.x.shape[0]
    assert d.edge_index.shape[1] == n * (n - 1)   # all ordered pairs


def test_forward_pass_batch_outputs_probabilities():
    graphs = [shot_to_graph(_shot(), "knn", 3), shot_to_graph(_shot(), "knn", 3)]
    loader = DataLoader(graphs, batch_size=2)
    model = GraphXG()
    model.eval()
    batch = next(iter(loader))
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (2,)                    # one per graph
    probs = torch.sigmoid(logits)
    assert ((probs >= 0) & (probs <= 1)).all()
