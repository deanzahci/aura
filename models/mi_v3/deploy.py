"""Simple deploy wrapper for mi_v3.

Expose a stable `Deployer` class that delegates to the FBcspDeployer implemented in infer.py.
"""
from .infer import FBcspDeployer


class Deployer(FBcspDeployer):
    """Compatibility wrapper — keeps the same API surface as other model deploy modules."""
    pass
