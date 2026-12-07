"""
machina.viz -- views of a model and of a solved design. Optional layer.

``import machina`` never imports this package, and this package imports
nothing on its own: each module is imported explicitly by the script that
needs it.

* :mod:`machina.viz.graph` -- the NLP-level wiring graph of a ``SolverBackend``
  (NetworkX, matplotlib; the ``viz`` extra). The former ``machina/viz.py``.
* :mod:`machina.viz.czml` -- CZML packets as plain dicts and a byte-stable
  writer. No dependency.
* :mod:`machina.viz.cesium` -- a static CesiumJS site around a CZML scene
  (page, token, models). No dependency: the browser does the rendering.
"""
