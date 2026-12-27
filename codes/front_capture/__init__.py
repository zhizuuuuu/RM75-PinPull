"""One attended approach and first grasp. Importing opens no devices."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DEPLOY = HERE.parents[1] / "pi05_deploy"
if str(DEPLOY) not in sys.path:
    sys.path.insert(0, str(DEPLOY))
