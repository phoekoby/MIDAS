"""
graph_analysis.py — Pod-level graph analysis for Kubernetes network flows
=================================================================================

Builds interaction graphs from Cilium/Hubble network flow data stored in ClickHouse.
Provides graph-level metrics and visualizations for the thesis.

Architecture:
  ClickHouse (cilium_netflow_raw / cilium_netflow_mv)
    → PodGraphBuilder (SQL → NetworkX graph per window)
    → Graph metrics (degree centrality, clustering, components)
    → Visualization (normal vs attack graphs)

Future work: GNN-based anomaly detection on these graphs.

Usage:
    from models.graph_analysis import PodGraphBuilder, visualize_graph_comparison
    builder = PodGraphBuilder(host="localhost")
    G_normal = builder.build_graph(start_normal, end_normal)
    G_attack = builder.build_graph(start_attack, end_attack)
    visualize_graph_comparison(G_normal, G_attack, "models/saved/figures/graph_comparison.png")
"""

import logging
import os
from datetime import datetime, timedelta, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import networkx as nx

    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False

try:
    from clickhouse_driver import Client

    HAS_CLICKHOUSE = True
except ImportError:
    HAS_CLICKHOUSE = False

log = logging.getLogger(__name__)

# ClickHouse settings
CH_HOST = os.getenv("CLICKHOUSE_HOST", "localhost")
CH_PORT = int(os.getenv("CLICKHOUSE_PORT", "9000"))
CH_DB = os.getenv("CLICKHOUSE_DB", "default")
CH_USER = os.getenv("CLICKHOUSE_USER", "otelcollector")
CH_PASS = os.getenv("CLICKHOUSE_PASSWORD", "")


class PodGraphBuilder:
    """
    Builds pod-level network interaction graphs from Cilium Hubble flows.

    Each graph represents pod-to-pod communication in a time window:
    - Nodes: pods (identified by namespace/pod_name)
    - Edges: network flows with attributes (bytes, packets, verdict)
    - Edge weight: total bytes transferred
    """

    def __init__(
        self,
        host: str = CH_HOST,
        port: int = CH_PORT,
        database: str = CH_DB,
        user: str = CH_USER,
        password: str = CH_PASS,
    ):
        if not HAS_NETWORKX:
            raise ImportError("networkx is required: pip install networkx")
        if not HAS_CLICKHOUSE:
            raise ImportError("clickhouse-driver is required: pip install clickhouse-driver")

        self.client = Client(
            host=host,
            port=port,
            database=database,
            user=user,
            password=password,
            connect_timeout=10,
            send_receive_timeout=120,
        )

    def build_graph(
        self,
        start: datetime,
        end: datetime,
        namespace_filter: str | None = None,
        min_bytes: int = 0,
    ) -> "nx.DiGraph":
        """
        Build a directed graph of pod interactions for a time window.

        Args:
            start: Window start time
            end: Window end time
            namespace_filter: Optional namespace to filter (None = all)
            min_bytes: Minimum bytes to include an edge

        Returns:
            NetworkX DiGraph with pod nodes and flow edges
        """
        ns_clause = ""
        params: dict = {"start": start, "end": end, "min_bytes": min_bytes}
        if namespace_filter:
            ns_clause = "AND (src_namespace = %(ns)s OR dst_namespace = %(ns)s)"
            params["ns"] = namespace_filter

        query = f"""
            SELECT
                src_namespace,
                src_pod,
                dst_namespace,
                dst_pod,
                verdict,
                count()                     AS flow_count,
                sum(bytes)                  AS total_bytes,
                uniqExact(dst_port)         AS unique_ports
            FROM cilium_netflow_mv
            WHERE Timestamp >= %(start)s
              AND Timestamp <  %(end)s
              AND src_pod != ''
              AND dst_pod != ''
              {ns_clause}
            GROUP BY src_namespace, src_pod, dst_namespace, dst_pod, verdict
            HAVING total_bytes >= %(min_bytes)s
            ORDER BY total_bytes DESC
        """

        try:
            rows = self.client.execute(query, params)
        except Exception as e:
            log.warning(f"ClickHouse query failed: {e}")
            rows = []

        G = nx.DiGraph()

        for row in rows:
            src_ns, src_pod, dst_ns, dst_pod, verdict, flow_count, total_bytes, unique_ports = row

            src_id = f"{src_ns}/{src_pod}"
            dst_id = f"{dst_ns}/{dst_pod}"

            # Add nodes with namespace attribute
            if src_id not in G:
                G.add_node(src_id, namespace=src_ns, pod=src_pod)
            if dst_id not in G:
                G.add_node(dst_id, namespace=dst_ns, pod=dst_pod)

            # Add/update edge
            if G.has_edge(src_id, dst_id):
                G[src_id][dst_id]["flow_count"] += flow_count
                G[src_id][dst_id]["total_bytes"] += total_bytes
                G[src_id][dst_id]["unique_ports"] += unique_ports
                if verdict == "DROPPED":
                    G[src_id][dst_id]["dropped"] = True
            else:
                G.add_edge(
                    src_id,
                    dst_id,
                    flow_count=flow_count,
                    total_bytes=total_bytes,
                    unique_ports=unique_ports,
                    dropped=(verdict == "DROPPED"),
                    weight=total_bytes,
                )

        log.info(
            f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges "
            f"({start.strftime('%H:%M')}-{end.strftime('%H:%M')})"
        )
        return G

    def build_graph_series(
        self,
        start: datetime,
        end: datetime,
        window_minutes: int = 5,
        namespace_filter: str | None = None,
    ) -> list[tuple[datetime, "nx.DiGraph"]]:
        """Build a series of graphs for consecutive time windows."""
        graphs = []
        current = start
        while current < end:
            window_end = min(current + timedelta(minutes=window_minutes), end)
            G = self.build_graph(current, window_end, namespace_filter)
            graphs.append((current, G))
            current = window_end
        return graphs


def compute_graph_metrics(G: "nx.DiGraph") -> dict:
    """
    Compute security-relevant graph metrics.

    Returns dict with:
        - n_nodes: number of pods
        - n_edges: number of flow edges
        - density: graph density
        - n_components: weakly connected components
        - max_out_degree: highest out-degree (potential scanner)
        - max_in_degree: highest in-degree (potential target)
        - mean_clustering: clustering coefficient (community structure)
        - cross_ns_edges: cross-namespace edge count (lateral movement)
        - dropped_edges: edges with DROPPED verdict
        - degree_centrality_max: max degree centrality
        - betweenness_max: max betweenness centrality (bottleneck)
    """
    if not HAS_NETWORKX:
        return {}

    if G.number_of_nodes() == 0:
        return {
            "n_nodes": 0, "n_edges": 0, "density": 0,
            "n_components": 0, "max_out_degree": 0, "max_in_degree": 0,
            "mean_clustering": 0, "cross_ns_edges": 0, "dropped_edges": 0,
            "degree_centrality_max": 0, "betweenness_max": 0,
        }

    # Basic
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    density = nx.density(G)

    # Components
    n_components = nx.number_weakly_connected_components(G)

    # Degree
    out_degrees = dict(G.out_degree())
    in_degrees = dict(G.in_degree())
    max_out = max(out_degrees.values()) if out_degrees else 0
    max_in = max(in_degrees.values()) if in_degrees else 0

    # Clustering (on undirected version)
    G_undir = G.to_undirected()
    mean_clustering = nx.average_clustering(G_undir)

    # Cross-namespace edges (lateral movement indicator)
    cross_ns = 0
    dropped = 0
    for u, v, data in G.edges(data=True):
        u_ns = G.nodes[u].get("namespace", "")
        v_ns = G.nodes[v].get("namespace", "")
        if u_ns and v_ns and u_ns != v_ns:
            cross_ns += 1
        if data.get("dropped", False):
            dropped += 1

    # Centrality
    deg_centrality = nx.degree_centrality(G)
    deg_max = max(deg_centrality.values()) if deg_centrality else 0

    betweenness = nx.betweenness_centrality(G)
    bet_max = max(betweenness.values()) if betweenness else 0

    return {
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "density": round(density, 4),
        "n_components": n_components,
        "max_out_degree": max_out,
        "max_in_degree": max_in,
        "mean_clustering": round(mean_clustering, 4),
        "cross_ns_edges": cross_ns,
        "dropped_edges": dropped,
        "degree_centrality_max": round(deg_max, 4),
        "betweenness_max": round(bet_max, 4),
    }


def visualize_graph(
    G: "nx.DiGraph",
    title: str = "Pod Network Graph",
    save_path: str | None = None,
    figsize: tuple = (12, 10),
    highlight_cross_ns: bool = True,
) -> None:
    """
    Visualize a pod interaction graph.

    Nodes colored by namespace, edge width by bytes,
    cross-namespace edges highlighted in red.
    """
    if not HAS_NETWORKX:
        log.warning("networkx not available, skipping visualization")
        return

    if G.number_of_nodes() == 0:
        log.warning("Empty graph, skipping visualization")
        return

    fig, ax = plt.subplots(figsize=figsize)

    # Layout
    if G.number_of_nodes() < 100:
        pos = nx.spring_layout(G, k=2.0, iterations=50, seed=42)
    else:
        pos = nx.kamada_kawai_layout(G)

    # Color nodes by namespace
    namespaces = list(set(G.nodes[n].get("namespace", "unknown") for n in G))
    ns_colors = plt.cm.Set3(np.linspace(0, 1, max(len(namespaces), 1)))
    ns_color_map = {ns: ns_colors[i] for i, ns in enumerate(namespaces)}
    node_colors = [ns_color_map.get(G.nodes[n].get("namespace", "unknown"), "gray") for n in G]

    # Edge properties
    edge_colors = []
    edge_widths = []
    for u, v, data in G.edges(data=True):
        u_ns = G.nodes[u].get("namespace", "")
        v_ns = G.nodes[v].get("namespace", "")
        is_cross = u_ns != v_ns and u_ns and v_ns

        if data.get("dropped"):
            edge_colors.append("red")
        elif is_cross and highlight_cross_ns:
            edge_colors.append("orange")
        else:
            edge_colors.append("gray")

        # Width proportional to log(bytes)
        bytes_val = data.get("total_bytes", 1)
        edge_widths.append(max(0.5, min(4.0, np.log10(bytes_val + 1) / 2)))

    # Draw
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=300, alpha=0.8, ax=ax)
    nx.draw_networkx_edges(
        G, pos, edge_color=edge_colors, width=edge_widths,
        alpha=0.6, arrows=True, arrowsize=10, ax=ax,
    )

    # Labels (shortened pod names)
    labels = {}
    for n in G:
        pod = G.nodes[n].get("pod", n)
        # Shorten: "my-deployment-abc123-xyz" → "my-dep..."
        short = pod[:12] + "..." if len(pod) > 15 else pod
        labels[n] = short

    nx.draw_networkx_labels(G, pos, labels, font_size=6, ax=ax)

    # Legend for namespaces
    from matplotlib.patches import Patch
    legend_patches = [Patch(facecolor=ns_color_map[ns], label=ns) for ns in sorted(namespaces)]
    if highlight_cross_ns:
        from matplotlib.lines import Line2D
        legend_patches.append(Line2D([0], [0], color="orange", linewidth=2, label="Cross-NS"))
        legend_patches.append(Line2D([0], [0], color="red", linewidth=2, label="Dropped"))
    ax.legend(handles=legend_patches, loc="upper left", fontsize=8, ncol=2)

    metrics = compute_graph_metrics(G)
    info = (
        f"Nodes: {metrics['n_nodes']} | Edges: {metrics['n_edges']} | "
        f"Components: {metrics['n_components']} | Cross-NS: {metrics['cross_ns_edges']} | "
        f"Clustering: {metrics['mean_clustering']:.3f}"
    )
    ax.set_title(f"{title}\n{info}", fontsize=11)
    ax.axis("off")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        fig.savefig(save_path.replace(".png", ".pdf"), bbox_inches="tight")
        log.info(f"Saved graph visualization: {save_path}")
    plt.close(fig)


def visualize_graph_comparison(
    G_normal: "nx.DiGraph",
    G_attack: "nx.DiGraph",
    save_path: str,
    title_normal: str = "Normal Operation",
    title_attack: str = "During Attack",
) -> None:
    """
    Side-by-side comparison of normal vs attack network graphs.
    """
    if not HAS_NETWORKX:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 10))

    for G, ax, title in [(G_normal, ax1, title_normal), (G_attack, ax2, title_attack)]:
        if G.number_of_nodes() == 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=14)
            ax.set_title(title)
            ax.axis("off")
            continue

        pos = nx.spring_layout(G, k=2.0, iterations=50, seed=42)

        namespaces = list(set(G.nodes[n].get("namespace", "unknown") for n in G))
        ns_colors = plt.cm.Set3(np.linspace(0, 1, max(len(namespaces), 1)))
        ns_map = {ns: ns_colors[i] for i, ns in enumerate(namespaces)}
        nc = [ns_map.get(G.nodes[n].get("namespace", ""), "gray") for n in G]

        edge_colors = []
        for u, v, data in G.edges(data=True):
            u_ns = G.nodes[u].get("namespace", "")
            v_ns = G.nodes[v].get("namespace", "")
            if data.get("dropped"):
                edge_colors.append("red")
            elif u_ns != v_ns:
                edge_colors.append("orange")
            else:
                edge_colors.append("gray")

        nx.draw_networkx_nodes(G, pos, node_color=nc, node_size=200, alpha=0.8, ax=ax)
        nx.draw_networkx_edges(G, pos, edge_color=edge_colors, alpha=0.5, arrows=True, arrowsize=8, ax=ax)

        metrics = compute_graph_metrics(G)
        info = (
            f"N={metrics['n_nodes']} E={metrics['n_edges']} "
            f"Cross-NS={metrics['cross_ns_edges']} Dropped={metrics['dropped_edges']}"
        )
        ax.set_title(f"{title}\n{info}", fontsize=11)
        ax.axis("off")

    plt.suptitle("Pod Network Graph: Normal vs Attack", fontsize=14, fontweight="bold")
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    fig.savefig(save_path.replace(".png", ".pdf"), bbox_inches="tight")
    log.info(f"Saved graph comparison: {save_path}")
    plt.close(fig)


def metrics_to_features(metrics_series: list[dict]) -> np.ndarray:
    """
    Convert a series of graph metrics dicts to feature vectors.

    Useful for incorporating graph metrics as additional modality features.

    Args:
        metrics_series: list of dicts from compute_graph_metrics()

    Returns:
        (N, F) numpy array where F = number of metric keys
    """
    if not metrics_series:
        return np.array([])

    keys = sorted(metrics_series[0].keys())
    return np.array([[m.get(k, 0) for k in keys] for m in metrics_series], dtype=np.float32)


# CLI interface

if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    p = argparse.ArgumentParser(description="Pod graph analysis from Cilium flows")
    p.add_argument("--hours", type=int, default=1, help="How many hours back to analyze")
    p.add_argument("--host", default=CH_HOST, help="ClickHouse host")
    p.add_argument("--namespace", default=None, help="Filter by namespace")
    p.add_argument("--out", default="models/saved/figures/pod_graph.png", help="Output path")
    args = p.parse_args()

    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=args.hours)

    builder = PodGraphBuilder(host=args.host)
    G = builder.build_graph(start, now, namespace_filter=args.namespace)

    metrics = compute_graph_metrics(G)
    print("\n=== GRAPH METRICS ===")
    for k, v in sorted(metrics.items()):
        print(f"  {k}: {v}")

    visualize_graph(G, title=f"Pod Network ({args.hours}h)", save_path=args.out)
    print(f"\nSaved: {args.out}")
