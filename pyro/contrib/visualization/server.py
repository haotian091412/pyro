# Copyright (c) 2017-2019 Uber Technologies, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import sys
import threading
from typing import Any, Callable, Dict, Optional

try:
    from flask import Flask, jsonify, render_template_string, request, send_from_directory

    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False

from pyro.contrib.visualization.graph_parser import parse_trace_to_graph


class VisualizationServer:
    """
    Flask server for Pyro model visualization.
    
    Provides:
    - REST API for parsing traces
    - Static file serving for frontend
    - Interactive visualization interface
    """

    def __init__(self, model: Optional[Callable] = None, port: int = 8080, host: str = "127.0.0.1"):
        """
        :param model: Optional Pyro model function to visualize
        :param port: Port to run the server on
        :param host: Host address to bind to
        """
        if not FLASK_AVAILABLE:
            raise ImportError(
                "Flask is required for the visualization server. "
                "Install it with: pip install flask"
            )

        self.model = model
        self.port = port
        self.host = host
        self.app = Flask(__name__, static_folder="static")
        
        self._setup_routes()

    def _setup_routes(self):
        """Setup Flask routes."""
        
        @self.app.route("/")
        def index():
            """Serve the main visualization page."""
            return self._get_index_html()

        @self.app.route("/api/health")
        def health():
            """Health check endpoint."""
            return jsonify({"status": "ok"})

        @self.app.route("/api/graph", methods=["POST"])
        def get_graph():
            """
            Parse a trace and return graph data.
            
            Priority order:
            1. If 'graph_data' is provided: use it directly
            2. If 'trace_data' is provided: parse it
            3. If model is registered: execute model
            4. Return error
            
            Expects JSON with:
            - graph_data: Optional pre-parsed graph data {nodes, edges}
            - trace_data: Optional trace data to parse
            - args/kwargs: Arguments for model execution
            """
            try:
                data = request.get_json() or {}
                
                if "graph_data" in data:
                    graph_data = data["graph_data"]
                    if not isinstance(graph_data, dict):
                        return jsonify({
                            "success": False,
                            "error": "graph_data must be a dictionary with 'nodes' and 'edges'"
                        }), 400
                    
                    if "nodes" not in graph_data:
                        graph_data["nodes"] = []
                    if "edges" not in graph_data:
                        graph_data["edges"] = []
                    if "node_names" not in graph_data:
                        graph_data["node_names"] = [n.get("name") for n in graph_data["nodes"]]
                    
                    return jsonify({
                        "success": True,
                        "graph": graph_data,
                        "model_name": data.get("model_name", "Custom Graph")
                    })
                
                if "trace_data" in data:
                    import pyro
                    from pyro.contrib.visualization.graph_parser import TraceGraphParser
                    
                    trace_data = data["trace_data"]
                    
                    if hasattr(trace_data, "nodes") and hasattr(trace_data, "edges"):
                        tr = trace_data
                    else:
                        return jsonify({
                            "success": False,
                            "error": "trace_data must be a Pyro Trace object with 'nodes' and 'edges'"
                        }), 400
                    
                    graph_data = parse_trace_to_graph(tr)
                    
                    return jsonify({
                        "success": True,
                        "graph": graph_data,
                        "model_name": data.get("model_name", "Trace Data")
                    })
                
                if self.model is not None:
                    import pyro
                    from pyro.poutine import trace
                    
                    model_args = data.get("args", [])
                    model_kwargs = data.get("kwargs", {})
                    
                    tr = trace(self.model, graph_type='dense').get_trace(*model_args, **model_kwargs)
                    graph_data = parse_trace_to_graph(tr)
                    
                    return jsonify({
                        "success": True,
                        "graph": graph_data,
                        "model_name": self.model.__name__ if hasattr(self.model, "__name__") else "model"
                    })
                else:
                    return jsonify({
                        "success": False,
                        "error": "No model registered. Provide 'graph_data', 'trace_data', or register a model."
                    }), 400
                    
            except Exception as e:
                import traceback
                return jsonify({
                    "success": False,
                    "error": str(e),
                    "type": type(e).__name__,
                    "traceback": traceback.format_exc()
                }), 500

        @self.app.route("/api/execute-model", methods=["POST"])
        def execute_model():
            """Execute the model with given arguments and return the trace."""
            try:
                if self.model is None:
                    return jsonify({
                        "success": False,
                        "error": "No model registered."
                    }), 400
                
                data = request.get_json() or {}
                model_args = data.get("args", [])
                model_kwargs = data.get("kwargs", {})
                
                import pyro
                from pyro.poutine import trace
                
                tr = trace(self.model, graph_type='dense').get_trace(*model_args, **model_kwargs)
                graph_data = parse_trace_to_graph(tr)
                
                return jsonify({
                    "success": True,
                    "graph": graph_data,
                    "model_name": self.model.__name__ if hasattr(self.model, "__name__") else "model"
                })
                
            except Exception as e:
                return jsonify({
                    "success": False,
                    "error": str(e),
                    "type": type(e).__name__
                }), 500

        @self.app.route("/api/example-models")
        def example_models():
            """Return example models that can be visualized."""
            examples = self._get_example_models()
            return jsonify(examples)

    def _get_index_html(self) -> str:
        """Get the main visualization page HTML."""
        html_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
        
        if os.path.exists(html_path):
            with open(html_path, "r") as f:
                return f.read()
        
        return self._get_default_html()

    def _get_default_html(self) -> str:
        """Return a default HTML page if static file not found."""
        return """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Pyro Probabilistic Graph Visualizer</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 0; padding: 20px; }
                h1 { color: #333; }
            </style>
        </head>
        <body>
            <h1>Pyro Probabilistic Graph Visualizer</h1>
            <p>Server is running. Please create the static/index.html file for the full visualization.</p>
        </body>
        </html>
        """

    def _get_example_models(self) -> Dict[str, Any]:
        """Return example model definitions."""
        return {
            "examples": [
                {
                    "name": "Simple Bayesian Network",
                    "description": "A simple example with Normal and Bernoulli distributions",
                    "code": """
import pyro
import pyro.distributions as dist
import torch

def simple_model():
    z = pyro.sample("z", dist.Normal(0, 1))
    x = pyro.sample("x", dist.Normal(z, 1))
    y = pyro.sample("y", dist.Bernoulli(torch.sigmoid(z)), obs=torch.tensor(1.0))
    return y
"""
                },
                {
                    "name": "Gaussian Mixture Model",
                    "description": "A mixture model with plate notation",
                    "code": """
import pyro
import pyro.distributions as dist
import torch

def gmm_model(data=None, n_components=3, n_samples=100):
    weights = pyro.sample("weights", dist.Dirichlet(torch.ones(n_components)))
    with pyro.plate("components", n_components):
        locs = pyro.sample("locs", dist.Normal(0, 10))
        scales = pyro.sample("scales", dist.LogNormal(0, 1))
    
    with pyro.plate("data", n_samples):
        assignments = pyro.sample("assignments", dist.Categorical(weights))
        pyro.sample("obs", dist.Normal(locs[assignments], scales[assignments]), obs=data)
"""
                }
            ]
        }

    def register_model(self, model: Callable):
        """Register a model function for visualization."""
        self.model = model

    def run(self, debug: bool = False):
        """Run the Flask server."""
        print(f"Starting Pyro Visualization Server at http://{self.host}:{self.port}")
        print(f"Press Ctrl+C to stop")
        self.app.run(host=self.host, port=self.port, debug=debug, use_reloader=False)

    def run_in_thread(self, debug: bool = False) -> threading.Thread:
        """Run the server in a background thread."""
        thread = threading.Thread(target=self.run, kwargs={"debug": debug}, daemon=True)
        thread.start()
        return thread


def run_visualization_server(
    model: Optional[Callable] = None,
    port: int = 8080,
    host: str = "127.0.0.1",
    debug: bool = False
) -> VisualizationServer:
    """
    Convenience function to start the visualization server.
    
    :param model: Optional Pyro model function to visualize
    :param port: Port to run the server on
    :param host: Host address to bind to
    :param debug: Whether to run in debug mode
    :return: VisualizationServer instance
    """
    server = VisualizationServer(model=model, port=port, host=host)
    server.run(debug=debug)
    return server
