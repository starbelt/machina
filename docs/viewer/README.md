# machina viewer: a CesiumJS display for optimized orbit designs

Author: Nathan Collins

Virginia Tech AOE 5984, Computer-Aided Space Mission Analysis, Fall 2026, Final Part 1.
Submitted to the Cesium Certified Developer Program (CesiumJS).

| Item | Location |
|---|---|
| Demonstration | https://starbelt.github.io/machina/ |
| Repository | https://github.com/starbelt/machina, branch `viz-cesium-prototype` |
| Page source | [`src/machina/viz/viewer_page/`](../../src/machina/viz/viewer_page/) |
| Bundle writer | [`src/machina/viz/viewer.py`](../../src/machina/viz/viewer.py) |
| Example | [`examples/coverage_viewer.py`](../../examples/coverage_viewer.py) |

![The page with the solution selected](img/overview.png)

## Project Summary

machina is a Python library that builds a space mission design problem from components and
solves it as a nonlinear program with CasADi and IPOPT. The solver returns a vector of numbers
and a status. That output does not show where the orbit is, when a ground site sees the
satellite, which constraints limit the design, or how the solver reached the result. The course
assignments and the CesiumJS examples display a scenario that the author defines. This
application displays the output of an optimization. One Python call after a solve writes a
folder of static files. A CesiumJS page reads the folder and shows the problem statement, the
design on a globe with a clock, the access analysis for the ground site, and each iterate of
the solver. The reported analysis values come from the model that the solver optimized, so the
display can be used to check the model and the result.

## Project Narrative

### Overview

The demonstration solves one problem and displays it.

| Part | Definition |
|---|---|
| Decision variables | Modified equinoctial elements `p, f, g, h, k` and the true longitude at the epoch, `L0` |
| Objective | Maximize `J`, the fraction of the interval `T` in which the site sees the satellite at or above the elevation mask |
| Interval `T` | 15 orbital periods from the epoch, 2026-12-08T00:00:00Z |
| Site | Washington DC: 38.9 deg N, 77.0 deg W, 0 km |
| Elevation mask | 10 deg |
| Constraints | Perigee altitude >= 200 km. Apogee altitude <= 1600 km |
| Bounds | `p` in [6578.137, 7978.137] km; `f, g` in [-0.3, 0.3]; `h, k` in [-1.5, 1.5]; `L0` in [-2 pi, 4 pi] rad |
| Initial guess | 500 km altitude, eccentricity 0.01, inclination 51.6 deg, RAAN 240 deg |
| Solver | IPOPT through CasADi `nlpsol`, tolerance 1e-8 |

```
J = (1/T) * integral from 0 to T of s(el(t) - 10 deg) dt
s(x) = 1 / (1 + exp(-a x)),  a = 20 per rad
```

`el(t)` is the elevation of the satellite at the site. `s` is a smooth step, so `J` is
differentiable.

The page has these parts.

| Part | Content |
|---|---|
| Top bar | Title. Time in view of the initial guess and of the displayed design. Design tabs. Camera buttons |
| Globe | Site with the elevation mask as a cone. Satellite track with a one-period trail. Orbit ring in the inertial frame. Link line between site and satellite inside the visit windows. Optional evaluation points of the objective, coloured by score |
| Problem panel | Statement and formula. Decision variables with bounds. Constraints with value, bounds, active flag and multiplier. Derived orbit elements. Fixed parameters. Solver status |
| Access panel | Elevation against time with the mask and the time in view shaded. Pass statistics. Look angles at the clock time. List of passes; a click moves the clock to the pass |
| Iterates panel | Slider and Play over the solver iterates. Objective against iteration. IPOPT `inf_pr` and `inf_du` against iteration with the tolerance |
| Error cards | One card per failure, with the file and a corrective action where known |

### Project Goal

1. Start the display from a solve with one call: `viewer.show(problem, result)`.
2. Display the optimized quantity, the constraints and the solver path.
3. Use one time standard in the model and in the display.
4. Take the reported analysis values from the model, not from the page.
5. Report every failure on the page.
6. Meet the CesiumJS project requirements of the Cesium Certified Developer Program.
7. Resolve the review items of the midterm version.

Midterm review items:

| Item | Change |
|---|---|
| State what the orbit is solved for and what constrains the optimizer | Problem panel: statement, formula, variables with bounds, constraints with activity and multipliers |
| Increase the number of evaluation points by a factor of 100 | The objective is evaluated at 2400 nodes (midterm: 24). The nodes can be drawn on the globe and on the elevation chart |
| Make the optimized measure clear | The objective is the fraction of time in view. The access panel shades that time on the elevation curve and reports it for the initial guess and the solution |
| The model had no epoch and a non-rotating Earth (found while writing the midterm version) | The model has an epoch and a rotating Earth. The exporter applies no frame alignment |

### Development

Steps, in the order built:

| Step | Content | Files |
|---|---|---|
| 1. Time standard | machina time is UTC seconds after 2000-01-01T12:00:00. GMST gives the Earth rotation angle. UT1 is taken equal to UTC. An `Epoch` component at the problem root gives one epoch to all components | `astro/time.py`, `astro/components/epoch.py` |
| 2. Coverage model | `J` is evaluated at 2400 nodes, uniform in true longitude, each weighted by its time interval. Node times are a closed form of the elements, so the NLP has no root-find | `astro/components/site_coverage.py`, `astro/transforms.py` |
| 3. Access analysis | After the solve: ephemeris on a 30 s grid, elevation, azimuth, range, visit windows, pass statistics. numpy only | `astro/access.py` |
| 4. Iterate recorder | `problem.build(record=True)` registers an `nlpsol` iteration callback. The result carries each iterate in physical units with IPOPT `inf_pr`, `inf_du` and `mu` | `solver/recorder.py` |
| 5. Bundle writer and server | `export`, `show`, `serve`. Each component can define `viz_scene(path, values)` to describe its part of the scene; the writer imports no orbit code | `viz/viewer.py`, `viz/czml.py` |
| 6. Page | 12 ES modules, no framework, no build step. CesiumJS 1.133 from the Cesium CDN | `viz/viewer_page/` |
| 7. Deployment | On push, GitHub Actions solves the problem, writes the bundle, checks every file that the manifest names, and deploys to GitHub Pages | `.github/workflows/pages.yml` |

Problems found and their resolutions:

| Problem | Resolution |
|---|---|
| The midterm objective scored 24 points of one orbit against a site fixed in the inertial frame. Its solution scored 0.164 by that measure and 0.060 time above the mask over 10 days with a rotating Earth | Steps 1 and 2. The objective is now a time integral with a rotating Earth |
| CesiumJS ignores `referenceFrame` on CZML polyline positions | Tracks are exported as sampled positions in the `FIXED` frame. The page builds the inertial orbit ring as a `PolylineCollection` with ICRF vertices and sets its model matrix from `Transforms.computeIcrfToFixedMatrix` each frame |
| The ICRF transforms need Earth orientation data that load asynchronously | The page awaits `Transforms.preloadIcrfFixed` over the scene interval before it builds the ring. On failure it shows a warning card and omits the ring |
| CesiumJS resolves a relative model URI in a CZML file against the URL of that file. A wrong URI is a 404 with no page error | Each design CZML names its models relative to itself (`../models/x.glb`). A test resolves the URI to the copied file |
| An exception in a `Clock` or `Scene` event listener stops the CesiumJS render loop. On the clock there is no message | Every such listener is wrapped by `errors.listener()`, which shows the error as a card |
| An exception in the `nlpsol` iteration callback stops IPOPT with `User_Requested_Stop` and raises no Python error | The recorder only copies data. `solve()` raises after the solver returns |
| An earlier, unscaled coverage problem converged only with a loosened IPOPT tolerance and stopped 23 % short of the optimum | `p` is scaled by the Earth radius and the altitude constraints by its square. The default tolerance is kept |
| The IPOPT iteration count depends on the CasADi build: 29 with 3.7.2 and 21 with 3.8.1 on Windows, 18 on the GitHub Actions runner (Linux). The optimum is the same | No test and no page element depends on the count |

### Result

| Quantity | Initial guess | Solution |
|---|---|---|
| Time in view, objective `J` | 2.27 % | 8.89 % |
| Time above 10 deg, hard mask | 2.07 % | 8.83 % |
| Interval `T` (15 periods) | 23.7 h | 27.7 h |
| Passes | 7 | 9 |
| Mean pass | 4 min 12 s | 16 min 16 s |
| Longest pass | 7 min 28 s | 18 min 56 s |
| Longest gap | 15 h 18 min | 12 h 07 min |
| Perigee / apogee altitude | 432 / 569 km | 912 / 1600 km |
| Eccentricity | 0.0100 | 0.0451 |
| Inclination | 51.60 deg | 56.38 deg |
| RAAN | 240.00 deg | 234.29 deg |
| Period | 94.6 min | 110.6 min |

- IPOPT status: `Solve_Succeeded`, 29 iterations (CasADi 3.7.2, Windows). The public
  demonstration is solved on the GitHub Actions runner in 18 iterations and reaches the
  same objective, 8.89 %.
- `J` by iterate, in percent: 2.27, 5.45, 7.39, 8.06, 8.74, 8.87, 8.88, 8.89. Later iterates
  change `J` by less than 0.01.
- The solution is 3.91 times the initial guess.
- The apogee constraint is active. The perigee constraint is inactive.
- The solution is a local optimum. The objective has several; a different initial guess can
  give a different design.
- Quadrature check: 9600 nodes score the solved design within 1e-5 of the 2400-node value.
  The example asserts this.
- Look angles computed in the browser from entity positions agree with the Python series at
  its sample times within 0.00014 deg in elevation, 0.0011 deg in azimuth and 3 m in range.
- The bundle for this solve has 30 designs (initial guess, solution, 28 intermediate
  iterates) in 81 files, 24.9 MB.
- Two processes write byte-identical bundles. A test asserts this.

Program requirements (CesiumJS/ion):

| Requirement | Evidence |
|---|---|
| Modern JavaScript | ES modules, `async`/`await`, no framework, no build step |
| All errors handled | `errors.js`. See Error handling below.|
| Time-dynamic data | CZML sampled positions over 15 orbits, link line shown by interval, clock-driven readout, iterate playback |
| Advanced camera control | Four camera modes in three reference frames, and the Next pass action |
| Geospatial analysis | Elevation, azimuth, range, visit windows and the mask: computed in Python, and recomputed in the browser at the clock time |
| API integration | `CzmlDataSource`, ion world imagery and terrain with a fallback provider, `Clock` and `Scene` events, primitive collections, `Transforms` |

### Next Steps

1. Final Part 2: process the review of the Cesium team.
2. Sun vector, eclipse intervals and sun visibility (Assignments 4 and 5).
3. Ground track, visibility footprint, link budget and bitrate (Assignments 7 and 8).
4. Study view: a table of designs from a parameter sweep. `manifest.files.table` is reserved. This is already a capability in machina that I want to being able to visualize beyond just optimization.
5. Several satellites and several sites in one problem. I need to further develop machina.
6. J2 perturbation or other higher-order orbital dynamics in the model.
7. A long-run coverage objective that needs no sampling. This is hard to do in combination with 6. but with Keplerian-only it's possible to not have a strict epoch.
8. Show a card when a model file fails to load. CesiumJS logs this to the console only.
9. Reduce the bundle size. Each design CZML repeats the elevation and range series of its JSON file. Nitpicky thing.


## Architecture

### Data flow

```mermaid
flowchart LR
    subgraph PY["Python: machina, CasADi, IPOPT"]
        direction TB
        A["Problem<br/>Epoch, SiteCoverage"]
        B["build(record=True), solve()<br/>SolutionResult, IterateLog"]
        C["viewer.export()<br/>one design per point"]
        D["viz_scene() of each component<br/>astro.access: ephemeris,<br/>look angles, visit windows"]
        E["viz.czml<br/>packets, byte-stable writer"]
        A --> B --> C --> D --> E
    end
    subgraph BUNDLE["Bundle, schema 1: static files"]
        direction TB
        F["manifest.json<br/>problem.json<br/>iterates.json"]
        G["designs/ID.json<br/>designs/ID.czml"]
        H["config.js<br/>models/*.glb"]
    end
    subgraph WEB["Browser: CesiumJS 1.133"]
        direction TB
        I["app.js<br/>boot, select(design)"]
        J["bundle.js<br/>fetch, schema check"]
        K["panel-problem.js<br/>panel-access.js<br/>panel-iterates.js"]
        L["viewer.js<br/>Viewer, ion, fallback"]
        M["designs.js<br/>CzmlDataSource, ring, points"]
        N["camera.js<br/>access-live.js"]
        I --> J
        I --> K
        I --> L --> M --> N
        N -- "time, look angles" --> K
        K -- "seek, select" --> I
    end
    C --> F
    E --> G
    C --> H
    F --> J
    G --> J
    G --> M
    H --> L
```

A design is one point in decision space: the initial guess, the solution, or an iterate.
Every design has the same two files, so the page displays all of them the same way.

### Bundle, schema 1

| File | Content |
|---|---|
| `manifest.json` | Title, statement, epoch, list of designs, default design, file names, model URIs |
| `problem.json` | Objective, variables, parameters and constraints with units, bounds and documentation; solver status |
| `designs/<id>.json` | Values, constraint activity, and the scene analysis: elevation series, visit windows, evaluation points |
| `designs/<id>.czml` | The same design as a CesiumJS scene: clock, site, mask, track in the `FIXED` frame, link line |
| `iterates.json` | Recorded solve only. Each iterate as columns: objective, variables, constraints, multipliers, `inf_pr`, `inf_du`, `mu`; the solver tolerance |
| `config.js` | The Cesium ion token. Generated. Never committed |
| `models/` | glTF files copied by role |

Times in a scene are seconds after the epoch. Angles are degrees. Lengths are kilometres.
Files are byte-stable: sorted keys, rounded floats, LF line ends, no timestamp, no absolute
path. `bundle.js` refuses a file whose `schema` is not 1.

### Python modules

| Module | Function |
|---|---|
| `machina.viz.viewer` | `export(out_dir, problem, result)` writes the bundle. `show(problem, result)` exports, serves and opens the browser. `serve(folder)` serves a bundle. `ion_token()` reads the token from the environment or `.env` |
| `machina.viz.czml` | CZML packets as dictionaries; byte-stable writer |
| `machina.astro.components.SiteCoverage` | The coverage model and its `viz_scene` hook |
| `machina.astro.components.Epoch` | The problem epoch |
| `machina.astro.access` | Ephemeris, look angles, visit windows, pass statistics |
| `machina.astro.time` | Time standard, GMST, ECI to ECEF |
| `machina.solver.recorder` | Iterate recorder |

`import machina` does not import `machina.viz`. A test enforces this.

### Page modules

| File | Uses CesiumJS | Function |
|---|---|---|
| `app.js` | no | Boot order, design selection, last error handler |
| `bundle.js` | no | Fetch and validate bundle files |
| `errors.js` | no | `ViewerError`, `report`, `guard`, `listener`, status line |
| `viewer.js` | yes | `Cesium.Viewer`, ion token, imagery and terrain, fallback, ICRF preload |
| `designs.js` | yes | Load a design CZML, swap designs, orbit ring, evaluation points, clock loop note |
| `camera.js` | yes | Camera modes and the Next pass action |
| `access-live.js` | yes | Clock listener; look angles at the clock time; clock seek |
| `panel-problem.js` | no | Problem panel |
| `panel-access.js` | no | Access panel |
| `panel-iterates.js` | no | Iterates panel |
| `chart.js` | no | SVG chart: lines, areas, points, bands, rules, cursor |
| `format.js` | no | Number, time and bound formats; DOM helper |

The panels are DOM and SVG only. Only four modules call CesiumJS.

### CesiumJS API use

| Purpose | API |
|---|---|
| Viewer and data | `Viewer`, `Ion.defaultAccessToken`, `ImageryLayer.fromWorldImagery`, `Terrain.fromWorldTerrain`, `TileMapServiceImageryProvider.fromUrl`, `EllipsoidTerrainProvider`, `ImageryLayer.errorEvent`, `Terrain.errorEvent` |
| Scene content | `CzmlDataSource.load`, `SampledPositionProperty.getValue`, `PolylineCollection`, `PointPrimitiveCollection`, `Material.fromType` |
| Frames | `Transforms.preloadIcrfFixed`, `Transforms.computeIcrfToFixedMatrix`, `Transforms.computeFixedToIcrfMatrix`, `Transforms.eastNorthUpToFixedFrame` |
| Camera | `Camera.flyTo`, `Camera.setView`, `Camera.lookAtTransform`, `Viewer.trackedEntity`, `Entity.viewFrom`, `ScreenSpaceCameraController.enableInputs` |
| Time and events | `Clock.onTick`, `Clock.onStop`, `Clock.multiplier`, `Scene.preUpdate`, `Scene.postUpdate`, `Scene.renderError`, `JulianDate` |
| Terrain query | `Globe.getHeight` |

### Camera modes

| Mode | Frame | Method |
|---|---|---|
| Home | Earth-fixed | `camera.flyTo` to a point above the site. Mouse input is free |
| Site | Site horizon | Each frame, `camera.setView` at the site, 2 m above the higher of the site height and the terrain, with heading = azimuth and pitch = elevation of the satellite. Mouse input is off |
| Track | Moves with the satellite | `viewer.trackedEntity` with `viewFrom` 9000 km behind and 6000 km above |
| Inertial | ICRF | Each frame, `camera.lookAtTransform` with the ICRF-to-fixed rotation. The Earth turns under the camera |
| Next pass | Action | Sets the clock 60 s before the next rise, sets the clock multiplier to 30, selects Site |

The Site camera and the look-angle readout use the same function, `lookAngles()`.

### Error handling

All failures end in `errors.report()`, which shows a card. The page keeps the parts that
still work: without the globe the panels remain; without a design file the globe remains.

| Failure | Page response |
|---|---|
| Bundle file missing, unreachable, not JSON, or wrong schema | Card with the file name and the corrective action |
| `config.js` missing | Warning card. Globe without ion data |
| No ion token | Warning card. Natural Earth II imagery from the CesiumJS build, no terrain |
| ion refuses the token or cannot be reached | Warning card. Imagery layer and terrain replaced by the fallback |
| CesiumJS did not load, or no WebGL | Card. Panels remain |
| Earth orientation data did not load | Warning card. No orbit ring |
| Render loop stopped (`Scene.renderError`) | Card |
| Exception in a clock or scene listener | Card, once per distinct message. The listener stays registered; the render loop continues |
| Design file failed to load | Card. The previous design stays on the globe |
| Uncaught error or unhandled promise rejection | Card (`window` `error` and `unhandledrejection` handlers) |

### Time and frames

- Model time: UTC seconds after 2000-01-01T12:00:00. UT1 is taken equal to UTC.
- Model ECI: the Earth-fixed axes rotated about z by GMST. No precession or nutation.
- Export: positions in the Earth-fixed frame, written to CZML as `FIXED`. No conversion in
  the page.
- CesiumJS ICRF is used for the orbit ring and the Inertial camera only.

## Supporting Documents

### Demonstration

https://starbelt.github.io/machina/

### Visuals

![Iterate 3 of the solve, on the public demonstration](img/iterates.png)

| View | File |
|---|---|
| Solution, all panels | [`img/overview.png`](img/overview.png), at the top of this document |
| Iterate 3 selected on the slider | [`img/iterates.png`](img/iterates.png), above |
| Screen recording | `img/viewer.mp4`, in the submission archive only. The file is 179 MB and is not stored in the repository |

### Run locally

Requirements: Python 3.10 or later; a browser with WebGL; network access to the Cesium CDN.

```bash
pip install -e .
python examples/coverage_viewer.py --models build/models    # solves, writes build/viewer
python -m machina.viz.viewer build/viewer                   # serves it, opens the browser
```

- Token: copy `.env.template` to `.env` and set `CESIUM_ION_TOKEN`. Without a token the page
  loads with Natural Earth II imagery and no terrain.
- Models: put `satellite.glb`, `iss.glb` and `ground_station.glb` in `build/models/`. They
  are attached to the release `viewer-assets` of the repository. Without `--models` the
  satellite and the site are drawn as points.
- A written bundle is a static folder. Any HTTP server can serve it, for example
  `python -m http.server 8000` in the bundle folder. It does not open from `file://`.

### Models

| Role | File | Source |
|---|---|---|
| Satellite (solution, iterates) | `satellite.glb` | Satellite Kit, wings part, NASA/Ames, https://science.nasa.gov/3d-resources/satellite-kit/ |
| Satellite (initial guess) | `iss.glb` | International Space Station (ISS) (A), NASA/Ames, https://science.nasa.gov/3d-resources/international-space-station-iss-a/ |
| Site | `ground_station.glb` | Radome, NASA/Ames, https://nasa3d.arc.nasa.gov/detail/radome |

The files are from NASA 3D Resources, which states that its assets are free and without
copyright. They are not in the git history.

### AI use

I used Claude Code to help me write code and documentation for this project, the same way I did for the midterm assignment. I specified requirements, the problem formulation (both for the original design of machina and for this viewer module), the behavior of every module, and verified and wrote code myself. 
