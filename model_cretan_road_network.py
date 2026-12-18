"""
The purpose of this script is to parse the graph data from a dataset of its edges,
analyse its statistical properties, calculate the most important centrality measures,
plot the network and the degree distributions. Also, comparisons are being made of given
input network with other well known complex networks as Erdos-Renyi and Small-World networks.

@author: Michail Liarmakopoulos (unless stated otherwise)

Example run:
    python3 model_cretan_road_network.py type_of_network

Prerequisities:
    networkx, matplotlib, numpy, scipy
"""

import networkx as nx
import matplotlib.pyplot as plt
from matplotlib import pyplot, patches
import scipy as sp
import numpy as np
from operator import itemgetter
import sys
from typing import List, Tuple, Dict, Optional

Graph = nx.classes.graph.Graph

# Fixed seed, so that the random networks and the layouts can be reproduced.
SEED = 2006

def parse_edges(input_filename: str) -> List[Tuple[str, str]]:
    """
    Parses the edges into a pair and returns a list of pairs.

    Args:
        input_filename (string): a tab delimited input file with the pairs of the nodes that create an edge

    Returns:
        list_of_edges (list): list with pairs of coded node names
    """
    with open(input_filename, 'r') as handle:
        list_of_edges = list()
        for line in handle:
            line = line.rstrip('\n')
            line = line.split('\t')
            line = tuple(line)
            list_of_edges.append(line)
    return list_of_edges


def parse_node_names(input_filename: str) -> Dict[str, str]:
    """
    Parses node names and returns a dictionary with the code name as a key and its real name as a value.

    Args:
        input_filename (string): a tab delimited input file with the pairs of the coded name and real name

    Returns:
        dict_of_nodes (dictionary): a dictionary with keys the coded name and values the corresponding real name
    """
    with open(input_filename, 'r') as handle:
        dict_of_nodes = dict()
        for line in handle:
            line = line.rstrip('\n')
            line = line.split('\t')
            dict_of_nodes[line[0]] = line[1]
    return dict_of_nodes


def create_network_from_edges(list_of_edges: List[Tuple[str, str]]) -> Graph:
    """
    Creates a network given a list of pairs with the edges.

    Args:
        list_of_edges (list): the list with the pairs of edges

    Returns:
        G (graph): the resulting graph/network
    """
    G = nx.Graph()
    G.add_edges_from(list_of_edges)
    return G

def draw_network(G: Graph, output_name: str, type_of_network: str=None) -> None:
    """
    Creates a drawing of the network, according to the selected type of network.

    Args:
        G (graph): the input graph
        output_name (string): the output name
        type_of_network (string): the type of network

    Returns:
        None. Just prints the image to a file into the folder data/
    """
    if type_of_network == "planar":
        nx.draw_planar(G, with_labels = True)
    elif type_of_network == "circular":
        nx.draw_circular(G, with_labels = True)
    elif type_of_network == "random":
        nx.draw(G, pos=nx.random_layout(G, seed=SEED), with_labels = True)
    elif type_of_network == "spectral":
        nx.draw_spectral(G, with_labels = True)
    elif type_of_network == "kamada_kawai":
        nx.draw_kamada_kawai(G, with_labels = True)
    elif type_of_network == "spring":
        nx.draw(G, pos=nx.spring_layout(G, seed=SEED), with_labels = True)
    elif type_of_network == "shell":
        nx.draw_shell(G, with_labels = True)
    else:
        nx.draw(G, with_labels = True)
    plt.savefig("images/" + output_name + "network_" + str(type_of_network) + ".png")
    plt.close()


def draw_ego_hub(G: Graph, output_name: str) -> None:
    """
    Draws the ego hub.

    Args:
        G (Graph): the input graph
        output_name (string): the output file name
    """
    # From https://networkx.github.io/documentation/latest/auto_examples/drawing/plot_ego_graph.html?highlight=hub
    node_and_degree = G.degree()
    (largest_hub, degree) = sorted(node_and_degree, key=itemgetter(1))[-1]
    # Create ego graph of main hub
    hub_ego = nx.ego_graph(G, largest_hub)
    # Draw graph
    pos = nx.spring_layout(hub_ego, seed=SEED)
    nx.draw(hub_ego, pos, node_color='b', node_size=300, with_labels=True)
    # Draw ego as large and red
    nx.draw_networkx_nodes(hub_ego, pos, nodelist=[largest_hub], node_size=300, node_color='r')
    plt.savefig("images/" + output_name + "ego_hub.png")
    plt.close()


def calculation_of_centrality_measures(G: Graph) -> Tuple[float, float, float, float, float, float]:
    """
    Calculates the centrality measures for a given graph G.

    Args:
        G (graph): input graph

    Returns:
        (DC, CC, BC, EC, HC, PC) (tuple): a tuple with the resulting centrality measures
    """
    DC = nx.algorithms.degree_centrality(G)
    CC = nx.algorithms.closeness_centrality(G)
    BC = nx.algorithms.betweenness_centrality(G)
    EC = nx.algorithms.eigenvector_centrality(G)
    HC = nx.algorithms.harmonic_centrality(G)
    PC = nx.algorithms.pagerank(G)
    return (DC, CC, BC, EC, HC, PC)


def print_network_options() -> None:
    """
    Prints the options for the drawing function when run from console.
    """
    print("Please insert type of network from the below:")
    print("planar")
    print("circular")
    print("random")
    print("spectral")
    print("kamada_kawai")
    print("spring")
    print("shell")
    print("Type: python3 model_cretan_road_network.py type_of_network")


def degrees_per_node(G: Graph) -> List[Tuple[str, float]]:
    """
    Calculates the degrees per each node.

    Args:
        G (graph): input graph G

    Returns:
        nx.degree(G) (list): a list with tuples where each tuple has as first value the code name of the network
                             and as second the degree number
    """
    return nx.degree(G)


def calculate_average_degree(G: Graph) -> float:
    """
    Calculates the average degree of a graph G.

    Args:
        G (Graph): the input graph

    Returns:
        avg_deg (float): the average degree of the graph, 2K/N (every edge adds 1 to the
                         degree of each of its two nodes)
    """
    N, K = G.order(), G.size()
    avg_deg = 2.0*K/N
    print("Nodes:",N)
    print("Edges:",K)
    print("Average degree:",avg_deg)
    return avg_deg


def draw_adjacency_matrix(G: Graph, output_name: str, node_order: list=None, partitions: list=[], colors: list =[]) -> None:
    """
    From : http://sociograph.blogspot.com/2012/11/visualizing-adjacency-matrices-in-python.html

    Creates the adjacency matrix and saves the image to file.

    Args:
        G (Graph): the input networkx graph
        node_order (optional): list of nodes, where each node in G
                                appears exactly once
        partitions (list): list of node lists, where each node in G appears
                           in exactly one node list
        colors (list): list of strings indicating what color each
                        partition should be

    If partitions is specified, the same number of colors needs to be
    specified.
    """
    adjacency_matrix = nx.to_numpy_array(G, dtype=bool, nodelist=node_order)

    #Plot adjacency matrix in toned-down black and white
    fig = pyplot.figure(figsize=(5, 5)) # in inches
    pyplot.imshow(adjacency_matrix,
                  cmap="Greys",
                  interpolation="none")

    # The rest is just if you have sorted nodes by a partition and want to
    # highlight the module boundaries
    print('partitions:', partitions)
    print('node_order:', node_order)
    assert len(partitions) == len(colors)
    ax = pyplot.gca()
    for partition, color in zip(partitions, colors):
        current_idx = 0
        for module in partition:
            ax.add_patch(patches.Rectangle((current_idx, current_idx),
                                          len(module), # Width
                                          len(module), # Height
                                          facecolor="none",
                                          edgecolor=color,
                                          linewidth="1"))
            current_idx += len(module)
    plt.savefig("images/" + output_name + "_adjacency_matrix.png")
    plt.close()


def create_histogram(G_histogram: List[int], output_name: str) -> None:
    """
    Inspired by: https://www3.nd.edu/~kogge/courses/cse60742-Fall2018/Public/StudentWork/Paradigms/NetworkX-Sikdar.pdf

    Creates histogram.

    Args:
        G_histogram (list): the input histogram data for the graph G
        output_name (string): the output file name
    """
    xs = range(len(G_histogram))
    plt.scatter(xs, G_histogram)
    plt.xlabel('degree')
    plt.ylabel('counts')
    plt.savefig("images/" + output_name + "histogram.png")
    plt.close()


def plot_degree_distribution(G: Graph, output_name: str) -> None:
    """
    Taken from: http://snap.stanford.edu/class/cs224w-2012/nx_tutorial.pdf

    Plots degree distribution of input graph.

    Args:
        G (Graph): the input graph
        output_name (string): the output file name
    """
    degs: Dict[int, int] = {}
    for n in G.nodes():
        deg = G.degree(n)
        if deg not in degs:
            degs[deg] = 0
        degs[deg] += 1
    items = sorted(degs.items())
    fig = plt.figure()
    ax = fig.add_subplot (111)
    ax.plot([k for (k,v) in items], [v for (k,v) in  items ],'bo--')
    ax.set_xscale('log')
    ax.set_yscale('log')
    plt.title(output_name + "Degree  Distribution")
    fig.savefig("images/" + output_name + "degree_distribution.png")
    plt.close()


def describe_random_network(G_er: Graph, label: str) -> None:
    """
    Prints and plots the same quantities as for Crete, for an Erdos-Renyi random network.

    Args:
        G_er (Graph): the random network
        label (string): used in the output file names, e.g. "matched" or "0.1"
    """
    draw_network(G_er, "erdos_renyi_" + label + "_", "circular")
    calculate_average_degree(G_er)
    create_histogram(nx.degree_histogram(G_er), "erdos_renyi_" + label + "_")
    plot_degree_distribution(G_er, "Erdos-Renyi_" + label)
    draw_adjacency_matrix(G_er, "Erdos-Renyi_" + label)
    # A random network may be disconnected: the diameter is that of its largest component.
    largest = G_er.subgraph(max(nx.connected_components(G_er), key=len))
    print("Erdos-Renyi_" + label + " diameter (largest component): ",
          nx.algorithms.distance_measures.diameter(largest))


def main() -> Optional[list]:
    try:
        type_of_network = sys.argv[1]
    except IndexError:
        print_network_options()
        return [0, "IndexError"]

    # Parse undirected edges to list of tuples
    list_of_edges = parse_edges("data/crt_edges_wo_weights.txt")

    # Parse names
    names_dict = parse_node_names("data/crt_vertices_names2.txt")
    print(names_dict)

    # Creation of the network
    G = create_network_from_edges(list_of_edges)

    # Calculation of centrality measures
    DC, CC, BC, EC, HC, PC = calculation_of_centrality_measures(G)

    # Clustering
    clustering = nx.algorithms.clustering(G)

    # Printing info of graph
    print(f"Graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")

    # Draw network
    draw_network(G, "crete", type_of_network)

    # Average degree
    avg_deg = calculate_average_degree(G)

    # Calculate the density of the graph
    density = nx.density(G)
    print("Density:",density)

    # Degree histogram
    dh = nx.degree_histogram(G)
    #print("Degree histogram:",dh)
    print('dh type:', type(dh))
    print('dh:',dh)
    create_histogram(dh, "crete_")

    # Degrees per node
    degrees = degrees_per_node(G)
    #print("Degrees per node:",degrees)

    # Adjacency matrix
    #adjacency_mat = nx.adjacency_matrix(G).todense()
    draw_adjacency_matrix(G, "Crete")

    # Degree distribution
    plot_degree_distribution(G, "Crete")

    # Diameter
    diameter = nx.algorithms.distance_measures.diameter(G)
    print("Crete diameter: ",diameter)

    # Find the biggest hub
    draw_ego_hub(G, "crete_")

    # Creation of some random graphs (Erdos-Renyi)
    # Same number of nodes and edges as Crete: the fair comparison.
    N, M = G.number_of_nodes(), G.number_of_edges()
    describe_random_network(nx.gnm_random_graph(N, M, seed=SEED), "matched")
    # Linking probability 0.1, as in the 2006 report (a little denser than Crete).
    describe_random_network(nx.erdos_renyi_graph(N, 0.1, seed=SEED), "0.1")
    # For a test over many random networks, see random_network_test.py.

    # # Scale free directed graph
    # scale_free_G = nx.scale_free_graph(68)
    # draw_network(scale_free_G, "scale_free_", "kamada_kawai")
    # dh_scalefree = nx.degree_histogram(scale_free_G)
    # create_histogram(dh_scalefree, "scale free_")
    # #print(dh_scalefree)
    # degrees_scalefree = degrees_per_node(scale_free_G)
    # #print(degrees_scalefree)
    # plot_degree_distribution(scale_free_G, "scale_free_")
    # draw_adjacency_matrix(scale_free_G, "scale_free_")
    # Diameter
    # diameter_scalefree = nx.algorithms.distance_measures.diameter(scale_free_G)
    # print("Scalefree network diameter: ",diameter_scalefree)

if __name__ == "__main__":
    main()

