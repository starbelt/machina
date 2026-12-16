// format.js -- how numbers, times and bounds are written everywhere on the page.

const MINUS = "−";

/** A number to `digits` significant digits, with a real minus sign; null reads as a dash. */
export function num(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "–";
  }
  if (value === 0) {
    return "0";
  }
  const magnitude = Math.abs(value);
  const text = magnitude >= 1e6 || magnitude < 1e-4
    ? magnitude.toExponential(Math.max(digits - 1, 0)).replace("e+", "e").replace("e-", `e${MINUS}`)
    : String(+magnitude.toPrecision(digits));
  return (value < 0 ? MINUS : "") + text;
}

/** A value that may be an array: one number, or how many and their range. */
export function value(v, digits = 5) {
  if (Array.isArray(v)) {
    const flat = v.flat(Infinity).filter((x) => x !== null);
    return flat.length
      ? `${flat.length} values, ${num(Math.min(...flat), 3)} to ${num(Math.max(...flat), 3)}`
      : "–";
  }
  return typeof v === "boolean" ? String(v) : num(v, digits);
}

/** A fraction as a percentage: 0.08886 -> "8.89 %". */
export function percent(fraction, decimals = 2) {
  return fraction === null || fraction === undefined ? "–"
    : `${(100 * fraction).toFixed(decimals)} %`;
}

/** The headline number in the format the bundle asks for. */
export function headline(spec, v) {
  return spec.format === "percent" ? percent(v) : num(v, 5);
}

/**
 * How many times better than the start a watched number is: value / start when more is
 * better, start / value when less is. null when either is not a positive number, because a
 * ratio means nothing then.
 */
export function gainRatio(spec, start, v) {
  if (!(start > 0) || !(v > 0)) {
    return null;
  }
  return spec.sense === "maximize" ? v / start : start / v;
}

/** [lb, ub] with open ends written as infinities. */
export function bounds(lb, ub) {
  const one = (b, sign) => (b === null || b === undefined ? `${sign}∞` : value(b, 5));
  return `[${one(lb, MINUS)}, ${one(ub, "+")}]`;
}

/** A duration in seconds as "18 min 56 s", "2 h 05 min" or "12.3 s". */
export function duration(seconds) {
  if (seconds === null || seconds === undefined) {
    return "–";
  }
  if (seconds < 59.95) {
    return `${seconds.toFixed(1)} s`;
  }
  // Rounded before it is split, so 1919.6 s reads "32 min 00 s" and not "31 min 60 s".
  const whole = Math.round(seconds);
  if (whole < 3600) {
    return `${Math.floor(whole / 60)} min ${String(whole % 60).padStart(2, "0")} s`;
  }
  const minutes = Math.round(seconds / 60);
  return `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, "0")} min`;
}

/** The UTC clock time `seconds` after the ISO epoch: "Dec 8 01:07:29". */
export function utc(epochIso, seconds) {
  const date = new Date(Date.parse(epochIso) + 1000 * seconds);
  const day = date.toLocaleDateString("en-US", {month: "short", day: "numeric", timeZone: "UTC"});
  return `${day} ${date.toISOString().slice(11, 19)}`;
}

/** The last segment of an instance path: "sat/p" -> "p". */
export function leaf(path) {
  return path.slice(path.lastIndexOf("/") + 1);
}

/** Linear interpolation of a series at x; x and the series' x are increasing. */
export function interpolate(xs, ys, x) {
  if (!xs.length || x <= xs[0]) { return ys[0] ?? null; }
  if (x >= xs[xs.length - 1]) { return ys[ys.length - 1]; }
  let lo = 0;
  let hi = xs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) { lo = mid; } else { hi = mid; }
  }
  const u = (x - xs[lo]) / (xs[hi] - xs[lo]);
  return ys[lo] + u * (ys[hi] - ys[lo]);
}

/** document.createElement with attributes and children in one call. */
export function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) { continue; }
    if (key === "class") { node.className = v; }
    else if (key === "text") { node.textContent = v; }
    else if (key.startsWith("on")) { node.addEventListener(key.slice(2), v); }
    else { node.setAttribute(key, v === true ? "" : v); }
  }
  for (const child of children.flat(Infinity)) {
    if (child !== null && child !== undefined && child !== false) {
      node.append(child);
    }
  }
  return node;
}
