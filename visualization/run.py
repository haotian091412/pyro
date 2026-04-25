# Copyright (c) 2017-2019 Uber Technologies, Inc.
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from visualization.server import create_app


def main():
    parser = argparse.ArgumentParser(
        description="SMC / MCMC Particle Evolution 3D Visualizer"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host address to bind to (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Port to listen on (default: 5000)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Enable debug mode (default: False)"
    )
    
    args = parser.parse_args()
    
    static_folder = Path(__file__).parent / "static"
    
    print("=" * 60)
    print("SMC / MCMC Particle Evolution 3D Visualizer")
    print("=" * 60)
    print()
    print("Starting server...")
    print(f"  Host: {args.host}")
    print(f"  Port: {args.port}")
    print(f"  Debug: {args.debug}")
    print()
    print("Open your browser and go to:")
    print(f"  http://localhost:{args.port}")
    print()
    print("Available algorithms:")
    print("  - MCMC (NUTS): No-U-Turn Sampler")
    print("  - MCMC (HMC): Hamiltonian Monte Carlo")
    print("  - SMC Filter: Sequential Monte Carlo")
    print()
    print("Features:")
    print("  - 3D point cloud visualization of particles")
    print("  - PCA dimensionality reduction from high-dim to 3D")
    print("  - Particle color based on weight/probability")
    print("  - Particle size based on importance")
    print("  - Animation playback of iteration steps")
    print("  - Particle trajectory visualization")
    print("  - Target distribution visualization")
    print("  - Key mechanisms: SMC resampling, MCMC accept/reject")
    print()
    print("Press Ctrl+C to stop the server")
    print("=" * 60)
    
    app = create_app(static_folder=str(static_folder))
    app.run(
        host=args.host,
        port=args.port,
        debug=args.debug,
        threaded=True
    )


if __name__ == "__main__":
    main()
