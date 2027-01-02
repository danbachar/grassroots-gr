from typing import Any, Optional
import pandas as pd
import numpy as np
import pickle
from load_data import Message, Hop, HostInfo, Topology, Configuration, ConfigurationWithRun # types needed otherwise the pickle load won't work
import os
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
class Metrics:
    def __init__(self, mean_latency: np.floating[Any], gini: float, s_score: float) -> None:
        self.mean_latency = mean_latency
        self.gini = gini
        self.s_score = s_score

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Metrics):
            return False
        return self.mean_latency == other.mean_latency and self.gini == other.gini and self.s_score == other.s_score
    
    def __hash__(self) -> int:
        return hash((self.mean_latency, self.gini, self.s_score))

class TopologyForConfig:
    def __init__(self, config: ConfigurationWithRun, topology: Topology) -> None:
        self.config = config
        self.topology = topology
    
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TopologyForConfig):
            return False
        return (self.config == other.config and 
                self.topology == other.topology)
    
    def __hash__(self) -> int:
        return hash((self.config, self.topology))
class MetricsForTopology(TopologyForConfig):
    mean_latency: np.floating[Any]
    median_latency: np.floating[Any]
    gini: float
    s_score: float

    def __init__(self, config: ConfigurationWithRun, topology: Topology, latencies: list[float]) -> None:
        """ calculate metrics per config and resulting topology: metrics per mode, run, max degree, comms range (mean latency per config)"""
        super().__init__(config, topology)

        self.mean_latency = np.mean(latencies)
        self.median_latency = np.median(latencies)
        degrees_list: list[int] = []
        for node_id in range(self.topology.get_number_of_nodes()):
            node_degree = self.topology.get_node_degree(str(node_id))
            degrees_list.append(node_degree)

        self.gini = calculate_gini_coefficient(degrees_list)
        num_links = self.topology.get_number_of_links()
        self.s_score = calculate_centralization_score(degrees_list, num_links)     
        self.mean_latency = np.mean(latencies)
        
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MetricsForTopology):
            return False
        return (self.mean_latency == other.mean_latency and 
                self.median_latency == other.median_latency and 
                self.gini == other.gini and 
                self.s_score == other.s_score and 
                super().__eq__(other))

    def __hash__(self) -> int:
        return hash((self.config, self.topology, self.mean_latency, self.median_latency, self.gini, self.s_score))

def calculate_gini_coefficient(values: list[int]) -> float:
    """
    Calculate the Gini coefficient for a list of values.
    
    The Gini coefficient measures inequality in a distribution.
    Returns a value between 0 (perfect equality) and 1 (perfect inequality).
    
    Args:
        values: List of numeric values (e.g., node degrees)
        
    Returns:
        Gini coefficient (0-1)
    """
    # Remove any NaN or infinite values
    values = [v for v in values if np.isfinite(v)]
    
    if len(values) == 0:
        return 0.0
    
    sorted_values = np.sort(np.array(values))
    n = len(sorted_values)
    
    # Calculate Gini coefficient
    # Formula: G = (2 * sum(i * x)) / (n * sum(x)) - (n + 1) / n
    cumsum = np.cumsum(sorted_values)
    total = cumsum[-1]
    
    if total == 0:
        return 0.0
    
    gini = (2.0 * np.sum((np.arange(1, n + 1) * sorted_values))) / (n * total) - (n + 1.0) / n
    return gini

def calculate_centralization_score(node_degrees: list[int], num_links: int) -> float:
    """
    Calculate the centralization score S for a distribution of node degrees.
    
    Formula: S = sum((a_i / C)^2) - 1/C
    where a_i is the node degree of node i, and C is the total number of edges
    
    Args:
        node_degrees: List of node degrees
        num_links: Number of edges/links between nodes
        
    Returns:
        Centralization score (higher means more centralized)
    """
    # Remove any NaN or infinite values
    degrees = [d for d in node_degrees if np.isfinite(d)]
    
    if len(degrees) == 0:
        return 0.0

    C = num_links if num_links > 0 else 1  # Avoid division by zero

    # Calculate S = sum((a_i / C)^2) - 1/C
    centralization = sum((a_i / C) ** 2 for a_i in degrees) - (1.0 / C)
    return centralization

def calculate_l0_norm(degrees: list[float]) -> float:
    """
    Calculate the L0 norm (sparsity) of node degrees.
    
    The L0 norm counts the number of non-zero elements, indicating how many
    nodes are actively participating in the network (have at least one connection).
    
    Args:
        degrees: List of node degrees
        
    Returns:
        Ratio of active nodes (L0 / total nodes), ranging from 0 to 1
    """
    # Count non-zero degrees (active nodes)
    non_zero_count = sum(1 for d in degrees if d > 0)
    
    # Return as ratio
    return non_zero_count / len(degrees)

def get_host_distance_matrix(messages: list[Message]):
    """
    Create a distance matrix between hosts using actual host coordinates.

    Args:
        messages: All messages with host coordinate information
        
    Returns:
        Distance_matrix
    """
    
    # Get all unique hosts
    hosts: dict[int, HostInfo] = {}
    for msg in messages:
        hosts[int(msg.source_host.host_id.split('_')[-1])] = msg.source_host
        hosts[int(msg.target_host.host_id.split('_')[-1])] = msg.target_host

    # Convert to sorted list for consistent indexing
    host_list = sorted(list(hosts))
    
    # Initialize distance matrix with NaN (no connection/data)
    n_hosts = len(host_list)
    distance_matrix = np.full((n_hosts, n_hosts), np.nan)
    
    # Calculate distances between all pairs of hosts using coordinates
    for i, host1_id in enumerate(host_list):
        host1 = hosts[host1_id]
        for j, host2_id in enumerate(host_list):
            host2 = hosts[host2_id]
            if i != j:
                distance = host1.distance_to(host2)
                distance_matrix[i][j] = distance
            elif i == j:
                distance_matrix[i][j] = 0.0  # Distance to self is 0
    
    return distance_matrix

def get_topology_matrix_from_connectivity(topology: Topology, n_hosts: int = 72):
    """
    Create a topology matrix from connectivity report data.
    
    Args:
        topology: Dictionary mapping node_id -> set of neighbor node_ids
        n_hosts: Number of hosts in the network (default 72)
        
    Returns:
        Binary topology matrix (1 if link exists, 0 otherwise)
    """
    topology_matrix = np.zeros((n_hosts, n_hosts))
    
    for node_id_str, neighbors in topology.connections.items():
        node_id = int(node_id_str)
        for neighbor_str in neighbors:
            neighbor_id = int(neighbor_str)
            topology_matrix[node_id, neighbor_id] = 1
    
    return topology_matrix

def plot_latency_vs_centralization(delivered_messages: list[Message], topologies: dict[ConfigurationWithRun, Topology]):
    """
    Plot mean latency vs Gini coefficient and S-score for different distance ranges.
    
    Arguments:
        - delivered_messages: list of all delivered messages (from randomized topologies)
        - topologies: randomized topologies by their configurations
    """
    ranges = sorted(set(config.range for config in topologies.keys()))
    if not ranges:
        raise ValueError("No ranges")

    # Pre-group messages by config
    grouped_messages: dict[ConfigurationWithRun, list[float]] = defaultdict(list)
    for msg in delivered_messages:
        if msg.delivery_time > 0:
            key = ConfigurationWithRun(run_number = msg.run, range=msg.communication_range, max_degree=msg.max_degree, mode=msg.mode, run_randomize_seed=1)
            grouped_messages[key].append(msg.delivery_time)
    data_points: list[MetricsForTopology] = []
    
    # latencies is an array containing the delivery times of all messages in the configuration
    for config, latencies in grouped_messages.items():
        topology = topologies.get(config)
        if not topology:
            maybes = [t for t in topologies if t.range == config.range and t.max_degree == config.max_degree and t.mode == config.mode]
            # print(f"maybes: {[m.__str__() for m in maybes]}")
            topology = topologies.get(maybes[0])
            # print(f"Warning: Topology not found for config {config}")
        metricsForTopology = MetricsForTopology(config, topology, latencies)
        data_points.append(metricsForTopology)

    
    # Split by distance
    low_ranges = [r for r in ranges if r <= 40]
    high_ranges = [r for r in ranges if r >= 50]
    
    def plot_for_range_group(data: list[MetricsForTopology], mode: int, ranges_to_plot: list[int], filename_suffix: str):
        """Helper to plot latency vs centralization metrics for a group of communication ranges"""
        
        # Create 2 subplots: Gini and S-score
        fig, axes = plt.subplots(2, 1, figsize=(10, 14))
        
        # Define markers for different ranges
        markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']
        colors = plt.cm.Paired(np.linspace(0.05, 0.95, len(ranges_to_plot)))
        
        # ax1: Latency vs Gini, ax2: latency vs s-score
        ax1, ax2 = axes[0], axes[1]
        
        minimum_recorded_latency = min([d.mean_latency for d in data if d.mean_latency > 0])
        for range_idx, comm_range in enumerate(ranges_to_plot):
            # Get all points for this mode and communication range
            # Filter: only max_degree >= 2
            points = [d for d in data if d.config.mode == mode and d.config.range == comm_range and d.config.max_degree >= 2] 
            
            if len(points) < 2:
                continue
                
            x_vals_gini = np.array([p.gini for p in points])
            x_vals_s_score = np.array([p.s_score for p in points])
            y_vals = np.array([p.mean_latency for p in points])
            y_vals[y_vals <= 0] = minimum_recorded_latency  # Avoid log(0)
            
            # Compute linear regression in log space (since y-axis is log scale)
            if (y_vals <= 0).any():
                print(f"Skipping range {comm_range}m due to non-positive latency values.")
                continue
            log_y_vals = np.log10(y_vals)
            
            # --- FIX START: GINI ---
            # Check if x_vals have variance. If std < 1e-10, points are vertical.
            stddev = np.std(x_vals_gini)
            if stddev > 1e-10:
                print(f"Range {comm_range}m has {stddev} stddev in Gini x values.")
                coeffs_gini = np.polyfit(x_vals_gini, log_y_vals, 1)
                poly_gini = np.poly1d(coeffs_gini)
                x_trend_gini = np.linspace(x_vals_gini.min(), x_vals_gini.max(), 100)
                y_trend_gini = 10 ** poly_gini(x_trend_gini)
                
                # Plot trend line
                ax1.plot(x_trend_gini, y_trend_gini, alpha=0.8, color=colors[range_idx], label=f'{int(comm_range)}m')
            else:
                print(f"Skipping Gini trend line for range {comm_range}m due to lack of variance in x values.")
            # --- FIX END ---

            # --- FIX START: S_SCORE ---
            stddev_sscore = np.std(x_vals_s_score)
            if stddev_sscore > 1e-10:
                print(f"Range {comm_range}m has {stddev_sscore} stddev in S-score x values.")
                coeffs_s_score = np.polyfit(x_vals_s_score, log_y_vals, 1)
                poly_s_score = np.poly1d(coeffs_s_score)
                x_trend_s_score = np.linspace(x_vals_s_score.min(), x_vals_s_score.max(), 100)
                y_trend_s_score = 10 ** poly_s_score(x_trend_s_score) 
                
                # Plot trend line
                ax2.plot(x_trend_s_score, y_trend_s_score, alpha=0.8, color=colors[range_idx], label=f'{int(comm_range)}m')
            # --- FIX END ---
            else:
                print(f"Skipping S-score trend line for range {comm_range}m due to lack of variance in x values.")
            
            # Plot scatter points (We always plot these, even if trend line fails)
            ax1.scatter(x_vals_gini, y_vals, 
                      marker=markers[range_idx % len(markers)],
                      color=colors[range_idx], 
                      alpha=0.3, 
                      s=20)
            ax2.scatter(x_vals_s_score, y_vals, 
                      marker=markers[range_idx % len(markers)],
                      color=colors[range_idx], 
                      alpha=0.3, 
                      s=20)
            
        
        ax1.set_xlabel('Gini Coefficient', fontsize=18)
        ax2.set_xlabel('Centralization Score S', fontsize=18)
        for ax in (ax1, ax2):
            ax.set_ylabel('Mean Latency (seconds)', fontsize=18)
            ax.tick_params(axis='both', which='major', labelsize=16)
            ax.grid(True, alpha=0.3)
            ax.set_yscale('log')

        # One legend, on the bottom (S-score) panel, two columns of ranges.
        # Add it only if items were actually labelled (avoids empty legend warning)
        if ax2.get_legend_handles_labels()[1]:
            ax2.legend(loc='upper right', title='Range', ncol=2,
                       fontsize=18, title_fontsize=18)
        
        plt.tight_layout()
        fpath=f'figures/latency_vs_centralization_{filename_suffix}.png'
        
        # Ensure directory exists before saving
        os.makedirs(os.path.dirname(fpath), exist_ok=True)
        
        print(f"Saving latency vs. centralization plot to {fpath}")
        plt.savefig(fpath, dpi=300, bbox_inches='tight')
        plt.close()

    # Generate plots for each mode, grouped by distance ranges
    # for mode in [0, 1]:
    for mode in [1]:
        mode_suffix = 'intra' if mode == 0 else 'inter'
        
        # if low_ranges:
        #     plot_for_range_group(data_points, mode, low_ranges, f"{mode_suffix}_low_dist")
        # if high_ranges:
        #     plot_for_range_group(data_points, mode, high_ranges, f"{mode_suffix}_high_dist")
        ranges = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90]
        plot_for_range_group(data_points, mode, ranges, f"{mode_suffix}_all_dist")        

def plot_topology_and_distance_matrices(all_messages: list[Message], topologies: dict[ConfigurationWithRun, Topology], ranges: Optional[list[int]] = None, max_degrees: Optional[list[int]] = None, modes: Optional[list[int]] = None):
    """
    Generate topology and distance matrix plots for each range and max_degree.
    
    Uses non-randomized topologies (run_randomize_seed=0, run=1) for consistent visualization.
    
    Creates combined plots with 1 row × 3 columns:
    - Left: Distance matrix (same for both modes)
    - Middle: Topology matrix for intra-cluster mode
    - Right: Topology matrix for inter-cluster mode
    """
    
    # Create directory for plots
    plots_dir = "figures/topology_distance_matrices"
    os.makedirs(plots_dir, exist_ok=True)
    
    # 1. Group ALL messages by config (Robust against filtering)
    messages_by_degree = defaultdict(list)
    for message in all_messages:
        key = (message.communication_range, message.mode, message.max_degree)
        messages_by_degree[key].append(message)

    # 2. Determine what to plot
    # If params are provided, use them. If not, infer from the data we just grouped.
    if not ranges:
        ranges = sorted(list(set(k[0] for k in messages_by_degree.keys())))
    if not max_degrees:
        max_degrees = sorted(list(set(k[2] for k in messages_by_degree.keys())))
    if not modes:
        modes = [0, 1]  # intra-cluster, inter-cluster
    
    # 3. Iterate and Plot
    # We iterate over the requested ranges/degrees
    for comm_range in ranges:
        for max_deg in max_degrees:
            print(f"Processing topology/distance matrices for range {comm_range}m, max_degree={max_deg}...")
            
            # Create figure with 1 row × 3 columns
            # One topology panel per requested mode, then the distance matrix
            # on the right (with modes=[1]: inter-cluster topology | distance).
            n_panels = len(modes) + 1
            fig, axes = plt.subplots(1, n_panels, figsize=(6.2 * n_panels, 5.3))
            
            # Plot topology matrices for the requested modes (left)
            for mode_idx, mode in enumerate(modes):
                ax_topo = axes[mode_idx]
                
                # Get non-randomized topology (run_randomize_seed=0, run=1)
                topology_key = ConfigurationWithRun(
                    range=comm_range, 
                    mode=mode, 
                    max_degree=max_deg, 
                    run_number=1, 
                    run_randomize_seed=0
                )
                
                if topology_key not in topologies:
                    key = [k for k in topologies.keys() if k.range == comm_range and k.mode == mode and k.max_degree == max_deg]
                    topology = topologies[key[0]]
                else: 
                    topology: Topology = topologies[topology_key]
                topology_matrix = get_topology_matrix_from_connectivity(topology)
                
                ax_topo.imshow(topology_matrix, cmap='binary', interpolation='nearest', 
                               vmin=0, vmax=1, origin='lower')
                ax_topo.set_ylabel('Host Index', fontsize=18)
                ax_topo.set_xlabel('Host Index', fontsize=18)
                ax_topo.tick_params(axis='both', which='major', labelsize=18)
            
            # Calculate distance matrix (same for both modes, use mode 0 messages)
            # We assume mode 0 exists for this config
            ax_dist = axes[-1]
            all_messages_mode0 = messages_by_degree.get((comm_range, 0, max_deg), [])
            
            if all_messages_mode0:
                distance_matrix = get_host_distance_matrix(all_messages_mode0)
                
                # Plot distance matrix (right)
                im_dist = ax_dist.imshow(distance_matrix, cmap='viridis', interpolation='nearest', origin='lower')
                ax_dist.set_xlabel('Host Index', fontsize=18)
                ax_dist.set_ylabel('Host Index', fontsize=18)
                ax_dist.tick_params(axis='both', which='major', labelsize=18)
                cbar_dist = plt.colorbar(im_dist, ax=ax_dist)
                cbar_dist.set_label('Distance (m)', fontsize=18)
                cbar_dist.ax.tick_params(labelsize=18)
            else:
                print(f"  Warning: No messages found for Range {comm_range}, Mode 0, Degree {max_deg}. Skipping distance matrix.")
                ax_dist.text(0.5, 0.5, "No Data", ha='center', va='center')

            plt.tight_layout()
            
            mode_suffix = f"_mode{modes[0]}" if len(modes) == 1 else ""
            plot_filename = f"{plots_dir}/range{int(comm_range)}_maxdeg{max_deg}_topology_distance{mode_suffix}.png"
            plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"  Saved: {plot_filename}")

def plot_centralization_metrics_examples():
    """
    Visualize centralization metrics with examples:
    - File 1: Sparse representation (concentrated distribution + metrics with adding zeros)
    - File 2: Redistributing mass (showing transition from sparse to uniform)
    Both files use horizontal layout (1 row × 2 columns)
    """
    os.makedirs('figures', exist_ok=True)

    max_nodes = 10
    
    # Calculate metrics for adding zeros
    gini_adding = []
    s_score_adding = []
    data = []
    for n in range(2, max_nodes + 1):
        data = [n] + [1] * (n)
        gini = calculate_gini_coefficient(data)
        s_score = calculate_centralization_score(data, num_links=n)
        gini_adding.append(gini)
        s_score_adding.append(s_score)
    
    # FILE 1: Sparse representation (horizontal layout)
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: Show the 10-element array with concentration (the largest star)
    initial_data = [10.0] + [1.0] * 9
    
    ax1.bar(range(len(initial_data)), initial_data, width=0.6, 
            color='steelblue', edgecolor='black', alpha=0.7)
    ax1.set_ylabel('Value', fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_xlim(-0.5, max_nodes - 0.5)
    ax1.set_xticks([])  # Remove x-axis ticks
    
    # Right: Both metrics for adding zeros
    x_adding = list(range(2, max_nodes + 1))
    
    ax2_twin = ax2.twinx()
    
    line1 = ax2.plot(x_adding, gini_adding, marker='o', linewidth=2.5, markersize=6, 
                     color='darkgreen', label='Gini Coefficient')
    ax2.set_xlabel('Number of Nodes', fontsize=11)
    ax2.set_ylabel('Gini Coefficient', fontsize=11, color='darkgreen')
    ax2.tick_params(axis='y', labelcolor='darkgreen')
    ax2.grid(True, alpha=0.3)
    
    line2 = ax2_twin.plot(x_adding, s_score_adding, marker='s', linewidth=2.5, markersize=6, 
                          color='darkorange', label='S-score')
    ax2_twin.set_ylabel('Centralization Score S', fontsize=11, color='darkorange')
    ax2_twin.tick_params(axis='y', labelcolor='darkorange')
    
    # Combine legends
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc='best')
    
    plt.tight_layout()
    plt.savefig('figures/centralization_sparse.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # FILE 2: Redistributing mass (horizontal layout)
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: Show the uniform distribution
    final_data = [1.0] * 10
    
    ax3.bar(range(len(final_data)), final_data, width=0.6, 
            color='steelblue', edgecolor='black', alpha=0.7)
    ax3.set_ylabel('Value', fontsize=11)
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.set_xlim(-0.5, max_nodes - 0.5)
    ax3.set_xticks([])  # Remove x-axis ticks
    
    # Right: Calculate and plot redistribution metrics using integer-only
    # degree sequences. We keep the total number of degrees (and hence
    # links) constant and move one degree at a time from nodes that are
    # above their target to nodes that are below their target. This
    # guarantees valid integer degree sequences and avoids fractional
    # degrees and nonsensical intermediate states.
    N = 10
    start = [N - 1] + [1] * (N - 1)  # star: center N-1, leaves 1
    total_degrees = sum(start)

    # Balanced target: distribute total_degrees as evenly as possible
    base = total_degrees // N
    rem = total_degrees % N
    target = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,2,2]

    current = start.copy()
    gini_redistributing = [calculate_gini_coefficient(current)]
    s_score_redistributing = [calculate_centralization_score(current, num_links=total_degrees // 2)]

    # Move degrees until we reach the balanced target (one degree per move)
    while current != target:
        donors = [i for i in range(N) if current[i] > target[i]]
        receivers = [i for i in range(N) if current[i] < target[i]]
        if not donors or not receivers:
            break

        donor = max(donors, key=lambda i: (current[i] - target[i], i))
        receiver = min(receivers, key=lambda i: (target[i] - current[i], i))

        current[donor] -= 1
        current[receiver] += 1
        g = calculate_gini_coefficient(current)
        gini_redistributing.append(g)
        s_score_redistributing.append(calculate_centralization_score(current, num_links=total_degrees // 2))
    if 1 in current:
        current = [n for n in current if n != 1]
        g = calculate_gini_coefficient(current)
        gini_redistributing.append(g)
        s_score_redistributing.append(calculate_centralization_score(current, num_links=total_degrees // 2))


    # normalize x over the number of integer moves we took
    x_redistributing = np.linspace(0, 1, len(gini_redistributing))

    ax4_twin = ax4.twinx()
    
    line3 = ax4.plot(x_redistributing, gini_redistributing, marker='o', linewidth=2.5, markersize=4, 
                     color='darkgreen', label='Gini Coefficient')
    ax4.set_ylabel('Gini Coefficient', fontsize=11, color='darkgreen')
    ax4.tick_params(axis='y', labelcolor='darkgreen')
    ax4.grid(True, alpha=0.3)
    ax4.set_xlim(-0.05, 1.05)
    
    line4 = ax4_twin.plot(x_redistributing, s_score_redistributing, marker='s', linewidth=2.5, markersize=4, 
                          color='darkorange', label='S-score')
    ax4_twin.set_ylabel('Centralization Score S', fontsize=11, color='darkorange')
    ax4_twin.tick_params(axis='y', labelcolor='darkorange')
    
    # Combine legends
    lines = line3 + line4
    labels = [l.get_label() for l in lines]
    ax4.legend(lines, labels, loc='best')
    
    plt.tight_layout()
    plt.savefig('figures/centralization_redistribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Centralization metrics plots saved!")
    print(f"  - centralization_sparse.png")
    print(f"  - centralization_redistribution.png")

def plot_metrics_grid(topologies: dict):
    """
    Generates a 3x2 grid of plots:
    Row 1: L0 Norm (Intra, Inter)
    Row 2: S-Score (Intra, Inter)
    Row 3: Gini (Intra, Inter)
    """
    print("Processing Metrics Grid (3x2)...")

    # 1. DATA PREPARATION
    topo_data = []
    
    for config, topology in topologies.items():
        if config.range >= 20:
            degrees = [topology.get_node_degree(str(i)) for i in range(topology.get_number_of_nodes())]
            
            # Calculate all three metrics
            # Assuming calculate_gini_coefficient and calculate_centralization_score are available in your scope
            # If not, ensure they are imported or defined.
            gini = calculate_gini_coefficient(degrees)
            s_score = calculate_centralization_score(degrees, topology.get_number_of_links())
            l0_norm = calculate_l0_norm(degrees)
            
            topo_data.append({
                'mode': config.mode,
                'range': config.range,
                'max_degree': config.max_degree,
                'gini': gini,
                's_score': s_score,
                'l0_norm': l0_norm
            })

    if not topo_data:
        print("No topology data found.")
        return

    df_topo = pd.DataFrame(topo_data)

    # 2. SANITIZE RANGES
    df_topo['range'] = df_topo['range'].round().astype(int)
    
    # Prepare sorting and string column for Legend
    df_topo = df_topo.sort_values('range')
    df_topo['range_str'] = df_topo['range'].astype(str)
    
    sorted_ranges = sorted(df_topo['range'].unique())
    hue_order = [str(r) for r in sorted_ranges]

    # 3. SETUP PLOT
    # 3 Rows, 2 Columns
    fig, axes = plt.subplots(3, 2, figsize=(14, 16))
    
    # Define the layout configuration
    # Format: (Row Index, Metric Column Name, Y-Label Title)
    rows_config = [
        (0, 'l0_norm', 'L0 Norm'),
        (1, 's_score', 'Centralization Score (S)'),
        (2, 'gini', 'Gini Coefficient')
    ]
    
    # Define Column configuration (Mode)
    # Format: (Col Index, Mode Value, Title Suffix)
    cols_config = [
        (0, 0, "Intra-Cluster"), # Intra
        (1, 1, "Inter-Cluster")  # Inter
    ]

    # 4. PLOTTING LOOP
    for row_idx, metric, ylabel in rows_config:
        for col_idx, mode_val, mode_title in cols_config:
            
            ax = axes[row_idx, col_idx]
            
            # Filter data for specific mode
            data_subset = df_topo[df_topo['mode'] == mode_val]
            
            sns.lineplot(
                data=data_subset,
                x='max_degree',
                y=metric,
                hue='range_str',
                hue_order=hue_order,
                palette='turbo',
                marker='o',
                linewidth=2.5,
                ax=ax,
                estimator='median',
                errorbar=('pi', 50),
                legend=(row_idx == 0 and col_idx == 0) # Temporary legend just to grab handles
            )
            
            # Grab handles from the first plot, then remove legend from all subplots
            if row_idx == 0 and col_idx == 0:
                handles, labels = ax.get_legend_handles_labels()
                ax.get_legend().remove()
            elif ax.get_legend():
                ax.get_legend().remove()

            # Formatting
            if row_idx == 0:
                ax.set_title(f'{mode_title}', fontsize=12)
            
            # Only show X label on bottom row
            if row_idx == 2:
                ax.set_xlabel('Maximum Allowed Node Degree', fontsize=11)
            else:
                ax.set_xlabel('')
                
            ax.set_ylabel(ylabel, fontsize=11)
            ax.grid(True, alpha=0.3)
            
            # Removed fixed Y-limits to allow auto-scaling based on data range
            # This eliminates dead space for metrics like L0 Norm (high values) or S-score (low values)

    # 5. GLOBAL LEGEND
    fig.legend(handles, labels, loc='lower center', 
               bbox_to_anchor=(0.5, 0.02), 
               ncol=len(sorted_ranges),    
               title="Communication Range (m)", 
               frameon=True, fontsize=10)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.08) # Make room for legend
    
    fpath = 'figures/correlations/metrics_grid_3x2.png'
    os.makedirs(os.path.dirname(fpath), exist_ok=True)
    plt.savefig(fpath, dpi=300)
    plt.close()
    print(f"Saved: {fpath}")


def plot_latency_degree_seaborn(delivered_messages: list, warmup_time: float = 1500):
    """
    Generates Grouped Violin Plots (Latency vs Max Degree).
    - Legend is below the graph.
    - Standard Y-axis ticks (powers of 10).
    """
    print("Processing Latency vs Degree (Seaborn)...")
    
    # 1. Filter Data & Create DataFrame
    data = []
    for m in delivered_messages:
        if (m.creation_time > warmup_time and 
            m.communication_range == 90 and 
            m.max_degree > 1 and 
            m.distance > 1 and 
            m.delivery_time > 0):
            
            data.append({
                'mode': m.mode,
                'range': m.communication_range,
                'degree': m.max_degree,
                'distance': m.distance,
                'latency': m.delivery_time,
                'log_latency': np.log10(m.delivery_time)
            })

    if not data:
        print("No data found after filtering.")
        return

    df = pd.DataFrame(data)

    # 2. Iterate Modes
    for mode_val, group_df in df.groupby('mode'):
        mode_name = "intra_cluster" if mode_val == 0 else "inter_cluster"
        comm_range = group_df['range'].iloc[0]
        
        # 3. Calculate Bins
        percentiles = [0, 33.33, 66.66, 100]
        bin_labels_base = ["Short", "Medium", "Long"]
        
        dist_values = group_df['distance'].values
        bins = np.percentile(dist_values, percentiles)
        
        final_labels = [f"{bin_labels_base[i]}" for i in range(3)]
            
        group_df['DistBin'] = pd.cut(group_df['distance'], bins=bins, labels=final_labels, include_lowest=True)
        group_df = group_df.dropna(subset=['DistBin'])

        # 4. Plotting
        fig, ax = plt.subplots(figsize=(14, 8))
        
        sns.violinplot(
            data=group_df,
            x='degree',
            y='log_latency',
            hue='DistBin',
            palette='Set2', 
            inner='quartile',
            cut=0, 
            linewidth=1,
            ax=ax
        )

        # 5. Formatting
        ax.set_xlabel('Maximum Allowed Node Degree', fontsize=12)
        ax.set_ylabel('Latency (Seconds)', fontsize=12)
        
        # --- STANDARD Y-AXIS ---
        # Get data range
        y_min = group_df['log_latency'].min()
        y_max = group_df['log_latency'].max()
        
        # Create standard ticks covering the full integer range
        # e.g. -2, -1, 0, 1, 2, 3
        y_ticks = np.arange(np.floor(y_min), np.ceil(y_max) + 1)
        
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([f"$10^{{{int(y)}}}$" for y in y_ticks])
        
        # Set limits to fit the ticks nicely
        ax.set_ylim(bottom=y_ticks[0], top=y_ticks[-1])
        
        ax.grid(True, axis='y', linestyle='--', alpha=0.3)
        
        # --- LEGEND BELOW ---
        plt.legend(title="Distance", loc='upper center', bbox_to_anchor=(0.5, -0.15), 
                   ncol=3, frameon=True)
        
        # Adjust layout
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.2)
        
        fpath = f'figures/seaborn_violin/lat_degree_{mode_name}_{int(comm_range)}.png'
        os.makedirs(os.path.dirname(fpath), exist_ok=True)
        plt.savefig(fpath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {fpath}")


def main():
    """Generate the figures used in the arXiv paper (paper-arxiv/main.tex)."""
    # Illustrative examples, no simulation data needed:
    # figures/centralization_sparse.png, figures/centralization_redistribution.png
    plot_centralization_metrics_examples()

    # Randomized topologies (load_data.py with randomize=1)
    with open("delivered_messages_randomized1.pkl", 'rb') as f:
        randomized_delivered_messages: list[Message] = pickle.load(f)
    with open("topologies_randomized1.pkl", 'rb') as f:
        randomized_topologies: dict[ConfigurationWithRun, Topology] = pickle.load(f)

    # Non-randomized topologies (load_data.py with randomize=0), for the
    # topology/distance matrix figure
    with open("pickle_backups/all_messages_randomized0.pkl", 'rb') as f:
        nonrandomized_all_messages: list[Message] = pickle.load(f)
    with open("pickle_backups/topologies_randomized0.pkl", 'rb') as f:
        nonrandomized_topologies: dict[ConfigurationWithRun, Topology] = pickle.load(f)

    # figures/topology_distance_matrices/range90_maxdeg5_topology_distance_mode1.png
    plot_topology_and_distance_matrices(nonrandomized_all_messages, nonrandomized_topologies, ranges=[90], max_degrees=[5], modes=[1])

    # figures/correlations/metrics_grid_3x2.png
    # (paper: centralization_metrics_vs_max_degree_all_metrics.png)
    plot_metrics_grid(randomized_topologies)

    # figures/latency_vs_centralization_inter_all_dist.png
    plot_latency_vs_centralization(randomized_delivered_messages, randomized_topologies)

    # figures/seaborn_violin/lat_degree_inter_cluster_90.png
    plot_latency_degree_seaborn(randomized_delivered_messages, warmup_time=1500)

    print("\nAll plots generated successfully!")


if __name__ == "__main__":
    main()
