"""
machina.viz -- views of a model and of a solved design. Optional layer.

``import machina`` never imports this package, and this package imports
nothing on its own: each module is imported explicitly by the script that
needs it.

* :mod:`machina.viz.graph` -- the NLP-level wiring graph of a ``SolverBackend``
  (NetworkX, matplotlib; the ``viz`` extra). The former ``machina/viz.py``.
* :mod:`machina.viz.czml` -- CZML packets as plain dicts and a byte-stable
  writer. No dependency.
* :mod:`machina.viz.viewer` -- one window on a problem: ``export`` writes the
  bundle a browser page reads (problem, designs, scenes), ``show`` serves it,
  ``ion_token`` reads the Cesium ion token. It imports no pack; components
  describe their own scene (``viz_scene``). The page itself is the folder
  ``viewer_page/`` (ES modules, CesiumJS; the browser does the rendering).
"""
