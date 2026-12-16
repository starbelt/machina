// errors.js -- the one place a failure becomes something the reader can see.
//
// Everything that can go wrong (a bundle file that will not load, a schema this page does not
// know, no WebGL, a refused ion token, a render error, a promise nobody caught) ends in
// report(). The page keeps whatever still works: a dead globe leaves the panels, a missing
// design leaves the globe.

const root = () => document.getElementById("errors");
const seen = new Set();

/** An error with a title for the card, and optionally the file and a hint on what to do. */
export class ViewerError extends Error {
  constructor(title, message, {file = null, hint = null, cause = undefined} = {}) {
    super(message, cause === undefined ? undefined : {cause});
    this.name = "ViewerError";
    this.title = title;
    this.file = file;
    this.hint = hint;
  }
}

/**
 * Show an error (or, with `warning`, a notice the page can live with) as a card.
 * The same message is shown once. Returns the card element, or null for a repeat.
 */
export function report(error, {title = null, warning = false} = {}) {
  const err = error instanceof Error ? error : new Error(String(error));
  const heading = title ?? err.title ?? "Something went wrong";
  const key = `${heading}|${err.message}`;
  (warning ? console.warn : console.error)(`[machina viewer] ${heading}: ${err.message}`, err);
  if (seen.has(key) || !root()) {
    return null;
  }
  seen.add(key);

  const card = document.createElement("div");
  card.className = warning ? "error-card warning" : "error-card";
  const close = document.createElement("button");
  close.textContent = "×";
  close.title = "Dismiss";
  close.addEventListener("click", () => { card.remove(); seen.delete(key); });
  const h3 = document.createElement("h3");
  h3.textContent = heading;
  const p = document.createElement("p");
  p.textContent = err.message;
  card.append(close, h3, p);
  if (err.file) {
    const code = document.createElement("code");
    code.textContent = err.file;
    card.append(code);
  }
  if (err.hint) {
    const hint = document.createElement("p");
    hint.textContent = err.hint;
    card.append(hint);
  }
  root().append(card);
  return card;
}

/** A short line under the globe ("Loading the solution..."); an empty string hides it. */
export function status(text) {
  const el = document.getElementById("status");
  if (el) {
    el.textContent = text;
    el.hidden = !text;
  }
}

/**
 * Show a status line for `ms` milliseconds, then hide it, unless something else (a
 * "Loading..." line, say) has replaced it meanwhile.
 */
export function flash(text, ms = 2500) {
  status(text);
  window.setTimeout(() => {
    if (document.getElementById("status")?.textContent === text) {
      status("");
    }
  }, ms);
}

/** Run `fn` (sync or async); a throw is reported under `title` and the result is undefined. */
export async function guard(title, fn) {
  try {
    return await fn();
  } catch (error) {
    report(error, {title});
    return undefined;
  }
}

/**
 * Wrap a function that is handed to CesiumJS as an event listener, so that a throw becomes
 * a card instead of escaping into CesiumJS. It matters most on viewer.clock (onTick,
 * onStop): an exception there stops CesiumJS's render loop, and CesiumJS neither raises an
 * event nor logs it. The listener keeps being called afterwards; one failure is reported
 * once, however often it repeats.
 */
export function listener(title, fn) {
  let last = null;
  return (...args) => {
    try {
      return fn(...args);
    } catch (error) {
      const text = String(error?.message ?? error);
      if (text !== last) {
        last = text;
        report(error, {title});
      }
      return undefined;
    }
  };
}

/** Catch what nothing else did: script errors and unhandled promise rejections. */
export function install() {
  window.addEventListener("error", (event) => {
    report(event.error ?? new Error(event.message), {title: "Unexpected error"});
  });
  window.addEventListener("unhandledrejection", (event) => {
    report(event.reason ?? new Error("A promise was rejected without a reason"),
           {title: "Unexpected error"});
  });
}
