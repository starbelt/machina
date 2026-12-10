// panel-problem.js -- what is solved, and where one design sits in it.
//
// The statement and formula of the objective, every decision variable between its bounds (the
// start as an orange tick, the shown design as a cyan one), every constraint with its value,
// bounds, whether it is active and its multiplier, and the fixed parameters. All of it is
// read from problem.json and the design's JSON.

import {byPath} from "./bundle.js";
import {bounds, duration, h, headline, leaf, num, value} from "./format.js";

const ELEMENT_ROWS = [
  ["perigee_alt_km", "Perigee altitude", "km"], ["apogee_alt_km", "Apogee altitude", "km"],
  ["inc_deg", "Inclination", "deg"], ["ecc", "Eccentricity", ""],
  ["raan_deg", "Node (RAAN)", "deg"], ["period_s", "Period", "s"],
];

function fraction(v, lb, ub) {
  if ([v, lb, ub].some((x) => typeof x !== "number") || !(ub > lb)) {
    return null;
  }
  return Math.min(Math.max((v - lb) / (ub - lb), 0), 1);
}

function tick(v, lb, ub, cls) {
  const at = fraction(v, lb, ub);
  return at === null ? null : h("i", {class: cls, style: `left: calc(${(100 * at).toFixed(2)}% - 1px)`});
}

function anyTrue(flag) {
  return Array.isArray(flag) ? flag.flat(Infinity).some(Boolean) : Boolean(flag);
}

function maxAbs(v) {
  if (v === null || v === undefined) { return null; }
  return Array.isArray(v) ? Math.max(...v.flat(Infinity).map((x) => Math.abs(x ?? 0))) : Math.abs(v);
}

export function createProblemPanel(root, problem) {
  const spec = problem.objective.headline;
  const variableSpec = byPath(problem.variables);
  const parameterSpec = byPath(problem.parameters);
  const constraintSpec = byPath(problem.constraints);

  const objective = h("div");
  const variables = h("div");
  const constraints = h("div");
  const derived = h("div");
  const parameters = h("details", {}, h("summary", {text: "Fixed parameters"}));
  const parameterBody = h("div");
  parameters.append(parameterBody);
  const solver = h("p", {class: "note"});

  const terms = problem.objective.terms.map((t) => t.name).join(" + ") || "nothing";
  root.replaceChildren(
    h("h2", {text: "Solved for"}),
    h("p", {text: problem.statement || "No statement was written for this problem."}),
    problem.objective.formula ? h("p", {class: "formula", text: problem.objective.formula}) : null,
    h("p", {class: "note", text:
      `${spec.sense === "maximize" ? "Maximized" : "Minimized"}: ${spec.label}. ` +
      `The solver minimizes ${terms}.`}),
    objective,
    h("h2", {text: "Decision variables"}), variables,
    h("h2", {text: "Constraints"}), constraints,
    derived,
    parameters,
    solver,
  );
  if (problem.solver) {
    solver.textContent = `${problem.solver.plugin}: ${problem.solver.status}` +
      (problem.solver.iterations === null ? "" : `, ${problem.solver.iterations} iterations`) +
      ". A local optimum: another start can end elsewhere.";
  } else {
    solver.textContent = "Not solved: this bundle holds the initial guess only.";
  }

  function setDesign(design, initial) {
    objective.replaceChildren(h("table", {class: "grid"},
      h("tr", {}, h("td", {text: `${spec.label} (${design.label})`}),
        h("td", {class: "num", text: `${headline(spec, design.headline)} ${spec.unit}`.trim()})),
      initial && initial.id !== design.id
        ? h("tr", {}, h("td", {text: `${spec.label} (${initial.label})`}),
            h("td", {class: "num", text: `${headline(spec, initial.headline)} ${spec.unit}`.trim()}))
        : null));

    const startValue = new Map((initial?.variables ?? []).map((row) => [row.path, row.value]));
    variables.replaceChildren(h("table", {class: "grid"},
      h("tr", {}, h("th", {text: "Variable"}), h("th", {class: "num", text: "Value"}),
        h("th", {text: "Bounds"}), h("th", {text: "Unit"})),
      design.variables.map((row) => {
        const meta = variableSpec.get(row.path) ?? {};
        const pinned = anyTrue(row.at_lower) || anyTrue(row.at_upper);
        const bar = h("div", {class: "range"},
          tick(startValue.get(row.path), meta.lb, meta.ub, "initial"),
          tick(row.value, meta.lb, meta.ub, ""));
        return [
          h("tr", {title: meta.doc || row.path, class: pinned ? "active" : null},
            h("td", {}, leaf(row.path), pinned ? h("span", {class: "tag on", text: "on bound"}) : null),
            h("td", {class: "num", text: value(row.value, 6)}),
            h("td", {text: bounds(meta.lb, meta.ub)}),
            h("td", {text: meta.unit ?? ""})),
          h("tr", {}, h("td", {colspan: 4}, bar)),
        ];
      })));

    constraints.replaceChildren(design.constraints.length ? h("table", {class: "grid"},
      h("tr", {}, h("th", {text: "Constraint"}), h("th", {class: "num", text: "Value"}),
        h("th", {text: "Bounds"}), h("th", {class: "num", text: "Multiplier"})),
      design.constraints.map((row) => {
        const meta = constraintSpec.get(row.path) ?? {};
        const scale = maxAbs(meta.scale) || 1;
        const violated = (maxAbs(row.violation) ?? 0) > 1e-6 * scale;
        const active = anyTrue(row.active);
        const state = violated ? h("span", {class: "tag bad", text: "violated"})
          : active ? h("span", {class: "tag on", text: "active"})
            : h("span", {class: "tag", text: "inactive"});
        return h("tr", {title: meta.doc || row.path, class: active ? "active" : null},
          h("td", {}, leaf(row.path), " ", state),
          h("td", {class: "num", text: value(row.value, 5)}),
          h("td", {text: bounds(meta.lb, meta.ub)}),
          h("td", {class: "num", text: row.multiplier === null ? "–" : value(row.multiplier, 3)}));
      })) : h("p", {class: "note", text: "This problem has no constraints beyond the bounds."}));

    const body = design.scene?.bodies?.[0];
    derived.replaceChildren();
    if (body?.elements) {
      derived.append(
        h("h2", {text: `Orbit of ${body.label}`}),
        h("table", {class: "grid"}, ELEMENT_ROWS.filter(([key]) => key in body.elements)
          .map(([key, label, unit]) => h("tr", {},
            h("td", {text: label}),
            h("td", {class: "num", text: key === "period_s"
              ? duration(body.elements[key]) : `${num(body.elements[key], 6)} ${unit}`.trim()})))),
        h("p", {class: "note", text:
          "Derived for display. The solver works in the variables above, never in these."}));
    }

    parameterBody.replaceChildren(h("table", {class: "grid"},
      design.parameters.map((row) => {
        const meta = parameterSpec.get(row.path) ?? {};
        return h("tr", {title: meta.doc || row.path},
          h("td", {text: row.path}), h("td", {class: "num", text: value(row.value, 8)}),
          h("td", {text: meta.unit ?? ""}));
      })));
    parameters.hidden = design.parameters.length === 0;
  }

  return {setDesign};
}
