// bundle.js -- read the files machina.viz.viewer.export() wrote, and refuse what is not one.
//
// Bundle v1 (schema: 1):
//   manifest.json        title, statement, epoch {iso, seconds}, designs[], default_design,
//                        files {problem, iterates, table}, models {role: uri}
//   problem.json         statement, objective {sense, terms[], headline, formula},
//                        variables[], parameters[], constraints[], solver
//   designs/<id>.json    objective, headline, variables[], parameters[], constraints[],
//                        values {path: value}, scene {epoch, window_s, bodies[], sites[],
//                        access[], samples[]} or null
//   designs/<id>.czml    the same design as a CesiumJS scene (loaded by designs.js)
//   iterates.json        a recorded solve only (manifest.files.iterates): count, and one
//                        entry per iterate in iteration[], design[] (the id of the design
//                        that draws it, or null), objective[], headline[], violation[],
//                        inf_pr[], inf_du[], mu[] (null when the solver reports none),
//                        tolerance, variables[] and constraints[] {path, value[], multiplier[]}
// Times in a scene are seconds after the epoch; angles are degrees; lengths kilometres.

import {ViewerError} from "./errors.js";

const SCHEMA = 1;

const base = new URL("./", window.location.href);
const designs = new Map();   // id -> Promise of the design JSON

/** The absolute URL of a path the manifest names (a design's czml, a model). */
export function url(relative) {
  return new URL(relative, base).href;
}

/** Fetch and parse one JSON file of the bundle; every failure names the file. */
async function fetchJson(relative) {
  let response;
  try {
    response = await fetch(url(relative), {cache: "no-cache"});
  } catch (cause) {
    throw new ViewerError("A bundle file could not be reached",
      "The request failed before the server answered.",
      {file: relative, hint: "Serve the bundle folder over HTTP (python -m http.server); a " +
                             "page opened from file:// cannot fetch.", cause});
  }
  if (!response.ok) {
    throw new ViewerError("A bundle file is missing",
      `The server answered ${response.status} ${response.statusText}.`.trim(),
      {file: relative, hint: "Write the bundle again with machina.viz.viewer.export()."});
  }
  try {
    return await response.json();
  } catch (cause) {
    throw new ViewerError("A bundle file is not JSON", cause.message, {file: relative, cause});
  }
}

function need(condition, file, message) {
  if (!condition) {
    throw new ViewerError("A bundle file is not what this page reads", message,
      {file, hint: `This page reads bundle schema ${SCHEMA}; write the bundle again with the ` +
                   "machina version this page came from."});
  }
}

export async function loadManifest() {
  const file = "manifest.json";
  const manifest = await fetchJson(file);
  need(manifest.schema === SCHEMA, file, `schema is ${JSON.stringify(manifest.schema)}.`);
  need(Array.isArray(manifest.designs) && manifest.designs.length > 0, file,
       "it lists no designs.");
  for (const design of manifest.designs) {
    need(typeof design.id === "string" && typeof design.data === "string", file,
         "a design has no id or no data file.");
  }
  need(manifest.designs.some((d) => d.id === manifest.default_design), file,
       `default_design ${JSON.stringify(manifest.default_design)} is not one of its designs.`);
  return manifest;
}

export async function loadProblem(manifest) {
  const file = manifest.files?.problem ?? "problem.json";
  const problem = await fetchJson(file);
  need(problem.schema === SCHEMA, file, `schema is ${JSON.stringify(problem.schema)}.`);
  for (const key of ["variables", "parameters", "constraints"]) {
    need(Array.isArray(problem[key]), file, `"${key}" is not a list.`);
  }
  need(problem.objective && problem.objective.headline, file, "it has no objective headline.");
  return problem;
}

/** The manifest's entry for a design id; throws for an id it does not list. */
export function entry(manifest, id) {
  const found = manifest.designs.find((d) => d.id === id);
  if (!found) {
    throw new ViewerError("Unknown design", `The bundle has no design "${id}".`,
                          {file: "manifest.json"});
  }
  return found;
}

/** One design's JSON, fetched once and cached; a failed fetch is retried on the next call. */
export function loadDesign(manifest, id) {
  if (!designs.has(id)) {
    const file = entry(manifest, id).data;
    const pending = fetchJson(file).then((design) => {
      need(design.schema === SCHEMA && design.id === id, file,
           `it is not design "${id}" of schema ${SCHEMA}.`);
      for (const key of ["variables", "constraints", "parameters"]) {
        need(Array.isArray(design[key]), file, `"${key}" is not a list.`);
      }
      return design;
    });
    pending.catch(() => designs.delete(id));
    designs.set(id, pending);
  }
  return designs.get(id);
}

/** The solver's iterates (iterates.json); only a bundle of a recorded solve has them. */
export async function loadIterates(manifest) {
  const file = manifest.files?.iterates;
  need(Boolean(file), "manifest.json", "it names no iterate log (files.iterates).");
  const log = await fetchJson(file);
  need(log.schema === SCHEMA, file, `schema is ${JSON.stringify(log.schema)}.`);
  need(Number.isInteger(log.count) && log.count >= 1, file,
       '"count" is not a whole number of iterates.');
  const column = (key) => Array.isArray(log[key]) && log[key].length === log.count;
  for (const key of ["iteration", "design", "objective", "headline"]) {
    need(column(key), file, `"${key}" does not have one entry per iterate.`);
  }
  for (const key of ["inf_pr", "inf_du"]) {
    need(log[key] === null || log[key] === undefined || column(key), file,
         `"${key}" does not have one entry per iterate.`);
  }
  const known = new Set(manifest.designs.map((d) => d.id));
  const stray = log.design.find((id) => id !== null && !known.has(id));
  need(stray === undefined, file, `it names design "${stray}", which manifest.json does not.`);
  return log;
}

/** Rows of problem.json by path, for joining a design's values to their units and docs. */
export function byPath(rows) {
  return new Map(rows.map((row) => [row.path, row]));
}
