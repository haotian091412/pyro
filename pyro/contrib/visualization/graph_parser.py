# Copyright (c) 2017-2019 Uber Technologies, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import torch


class TraceGraphParser:
    """
    Parse Pyro trace into a graph structure suitable for visualization.
    
    Extracts:
    - Sample sites with distribution type, observed status, shape info
    - Dependency relationships between nodes
    - Plate context information
    """

    def __init__(self, trace):
        """
        :param trace: Pyro Trace object from poutine.trace
        """
        self.trace = trace
        self.nodes = OrderedDict()
        self.edges = []
        self._parse()

    def _parse(self):
        """Parse the trace into nodes and edges."""
        for name, site in self.trace.nodes.items():
            if site["type"] == "sample":
                node_info = self._extract_node_info(name, site)
                self.nodes[name] = node_info
            elif site["type"] == "param":
                node_info = self._extract_param_info(name, site)
                self.nodes[name] = node_info

        for source, target in self.trace.edges:
            if source in self.nodes and target in self.nodes:
                self.edges.append({"source": source, "target": target})

    def _extract_node_info(self, name: str, site: Dict[str, Any]) -> Dict[str, Any]:
        """Extract detailed information from a sample site."""
        dist = site.get("fn", None)
        value = site.get("value", None)
        
        dist_type = self._get_distribution_name(dist)
        
        batch_shape = getattr(dist, "batch_shape", ())
        event_shape = getattr(dist, "event_shape", ())
        value_shape = getattr(value, "shape", ()) if value is not None else ()
        
        cond_indep_stack = site.get("cond_indep_stack", ())
        plates = self._extract_plates(cond_indep_stack)
        
        is_observed = site.get("is_observed", False)
        
        info = {
            "name": name,
            "type": "sample",
            "distribution": dist_type,
            "is_observed": is_observed,
            "batch_shape": list(batch_shape),
            "event_shape": list(event_shape),
            "value_shape": list(value_shape),
            "plates": plates,
            "predecessors": list(self.trace.predecessors(name)),
            "successors": list(self.trace.successors(name)),
        }
        
        if dist is not None:
            info["distribution_details"] = self._get_distribution_details(dist)
        
        return info

    def _extract_param_info(self, name: str, site: Dict[str, Any]) -> Dict[str, Any]:
        """Extract detailed information from a param site."""
        value = site.get("value", None)
        value_shape = getattr(value, "shape", ()) if value is not None else ()
        
        info = {
            "name": name,
            "type": "param",
            "value_shape": list(value_shape),
            "predecessors": list(self.trace.predecessors(name)),
            "successors": list(self.trace.successors(name)),
        }
        
        return info

    def _get_distribution_name(self, dist) -> str:
        """Get the distribution class name."""
        if dist is None:
            return "Unknown"
        return dist.__class__.__name__

    def _get_distribution_details(self, dist) -> Dict[str, Any]:
        """Extract distribution parameters for display."""
        details = {}
        
        param_names = []
        if hasattr(dist, "arg_constraints"):
            param_names = list(dist.arg_constraints.keys())
        
        for param_name in param_names:
            if hasattr(dist, param_name):
                param_value = getattr(dist, param_name)
                if isinstance(param_value, torch.Tensor):
                    details[param_name] = {
                        "type": "tensor",
                        "shape": list(param_value.shape),
                        "dtype": str(param_value.dtype),
                    }
                else:
                    details[param_name] = {
                        "type": "scalar",
                        "value": str(param_value),
                    }
        
        return details

    def _extract_plates(self, cond_indep_stack) -> List[Dict[str, Any]]:
        """Extract plate information from cond_indep_stack."""
        plates = []
        for frame in cond_indep_stack:
            plate_info = {
                "name": frame.name,
                "size": frame.size,
                "dim": frame.dim,
                "vectorized": frame.vectorized,
            }
            plates.append(plate_info)
        return plates

    def to_dict(self) -> Dict[str, Any]:
        """Convert the parsed graph to a dictionary."""
        return {
            "nodes": list(self.nodes.values()),
            "edges": self.edges,
            "node_names": list(self.nodes.keys()),
        }

    def to_json(self) -> str:
        """Convert the parsed graph to JSON string."""
        return json.dumps(self.to_dict(), indent=2)


def parse_trace_to_graph(trace) -> Dict[str, Any]:
    """
    Convenience function to parse a Pyro trace into a graph structure.
    
    :param trace: Pyro Trace object from poutine.trace
    :return: Dictionary containing nodes and edges
    """
    parser = TraceGraphParser(trace)
    return parser.to_dict()
