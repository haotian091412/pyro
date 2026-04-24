import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

if parent_dir in sys.path:
    sys.path.remove(parent_dir)

if '' in sys.path:
    sys.path.remove('')

if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

if not any('site-packages' in p for p in sys.path):
    import site
    for sp in site.getsitepackages():
        if sp not in sys.path:
            sys.path.insert(0, sp)

from app import app

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
