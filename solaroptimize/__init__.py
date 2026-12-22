"""SolarOptimize: shadow-aware Stein variational panel flow for 3D solar geometry.

Library quick start::

    import solaroptimize as so
    scene = so.Scene(width=2, depth=2, height=2,
                     lights=[so.SunPath(latitude=39.77, longitude=-86.16, period="year")])
    result = so.optimize(scene, iterations=600)
    print(result.summary())
"""
from . import materials
from .api import Result, evaluate_design, load, optimize
from .light import DirectionalLight, LightPath, LightSamples, PointLight, SunPath, parse_keyframes
from .materials import Material
from .model import Optics, evaluate, gradient
from .optimizer import Snapshot, SwarmOptimizer
from .baseline import baselines
from .scene import Connection, PanelSpec, Scene, Settings
from .supports import SupportResult, Supports, generate_supports

__all__ = [
    "Scene", "PanelSpec", "Connection", "Settings", "Supports", "SupportResult", "generate_supports", "baselines", "Material", "materials",
    "PointLight", "DirectionalLight", "SunPath", "LightPath", "LightSamples", "parse_keyframes",
    "optimize", "evaluate_design", "load", "Result",
    "SwarmOptimizer", "Snapshot", "Optics", "evaluate", "gradient",
]
__version__ = "0.3.0"
