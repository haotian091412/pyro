# Copyright (c) 2017-2019 Uber Technologies, Inc.
# SPDX-License-Identifier: Apache-2.0
"""
Test script for Pyro Probabilistic Graph Visualization.
"""

import torch
import pyro
import pyro.distributions as dist
from pyro.poutine import trace
from pyro.contrib.visualization.graph_parser import TraceGraphParser, parse_trace_to_graph


def simple_model():
    """A simple Bayesian network model."""
    z = pyro.sample("z", dist.Normal(0, 1))
    x = pyro.sample("x", dist.Normal(z, 1))
    y = pyro.sample("y", dist.Bernoulli(torch.sigmoid(z)), obs=torch.tensor(1.0))
    theta = pyro.param("theta", torch.ones(10, 5))
    return y


def gmm_model(data=None, n_components=3, n_samples=100):
    """Gaussian Mixture Model with plate notation."""
    weights = pyro.sample("weights", dist.Dirichlet(torch.ones(n_components)))
    with pyro.plate("components", n_components):
        locs = pyro.sample("locs", dist.Normal(0, 10))
        scales = pyro.sample("scales", dist.LogNormal(0, 1))
    
    with pyro.plate("data", n_samples):
        assignments = pyro.sample("assignments", dist.Categorical(weights))
        pyro.sample("obs", dist.Normal(locs[assignments], scales[assignments]), obs=data)


def test_graph_parser():
    """Test the TraceGraphParser with a simple model."""
    print("Testing TraceGraphParser with simple_model...")
    
    tr = trace(simple_model).get_trace()
    print(f"Trace nodes: {list(tr.nodes.keys())}")
    
    parser = TraceGraphParser(tr)
    graph_data = parser.to_dict()
    
    print(f"\nParsed graph:")
    print(f"  Number of nodes: {len(graph_data['nodes'])}")
    print(f"  Number of edges: {len(graph_data['edges'])}")
    
    print("\nNodes:")
    for node in graph_data['nodes']:
        print(f"  - {node['name']}: type={node['type']}")
        if node['type'] == 'sample':
            print(f"      distribution={node['distribution']}")
            print(f"      is_observed={node['is_observed']}")
            print(f"      batch_shape={node['batch_shape']}")
            print(f"      event_shape={node['event_shape']}")
    
    print("\nEdges:")
    for edge in graph_data['edges']:
        print(f"  - {edge['source']} -> {edge['target']}")
    
    return graph_data


def test_gmm_parser():
    """Test the parser with a GMM model using plates."""
    print("\n\nTesting TraceGraphParser with gmm_model...")
    
    tr = trace(gmm_model).get_trace()
    print(f"Trace nodes: {list(tr.nodes.keys())}")
    
    graph_data = parse_trace_to_graph(tr)
    
    print(f"\nParsed graph:")
    print(f"  Number of nodes: {len(graph_data['nodes'])}")
    print(f"  Number of edges: {len(graph_data['edges'])}")
    
    print("\nNodes with plate info:")
    for node in graph_data['nodes']:
        if node.get('plates') and len(node['plates']) > 0:
            print(f"  - {node['name']}: plates={node['plates']}")
    
    return graph_data


def test_json_export():
    """Test JSON export functionality."""
    print("\n\nTesting JSON export...")
    
    tr = trace(simple_model).get_trace()
    parser = TraceGraphParser(tr)
    
    json_str = parser.to_json()
    print("JSON output (first 500 chars):")
    print(json_str[:500])
    
    return json_str


if __name__ == "__main__":
    pyro.clear_param_store()
    
    print("=" * 60)
    print("Pyro Probabilistic Graph Visualization - Tests")
    print("=" * 60)
    
    test_graph_parser()
    test_gmm_parser()
    test_json_export()
    
    print("\n\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)
    print("\nTo visualize your model:")
    print("1. Use the following code pattern:")
    print("""
    from pyro.contrib.visualization import run_visualization_server
    
    def your_model():
        # your Pyro model here
        pass
    
    run_visualization_server(model=your_model, port=8080)
""")
    print("2. Open http://localhost:8080 in your browser")
