// Module worker: runs Python (Pyodide) off the main thread so drawing stays responsive.
// Messages in:  {id, points: [[x, y], ...], algorithms: [{name, params}, ...]}
// Messages out: {type: "status", text} | {type: "ready"} | {type: "fatal", text}
//               {type: "result", id, name, labels | error, ms}
//               {type: "done", id}

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const { loadPyodide } = await import(PYODIDE + "pyodide.mjs");
const SOURCES = [
  "deltric.py", "utils_pruning.py", "utils_component_growth.py",
  "plot_seed_component_recomputed_growth.py", "plot_seed_component_metrics.py",
  "hdbscan_comparison.py",
];

const status = (text) => postMessage({ type: "status", text });

async function boot() {
  status("Loading the Python runtime…");
  const py = await loadPyodide({ indexURL: PYODIDE });
  status("Loading NumPy, SciPy, scikit-learn and NetworkX…");
  await py.loadPackage(["numpy", "scipy", "scikit-learn", "networkx"], {
    messageCallback: () => {},
  });
  status("Loading DelTriC…");
  py.FS.mkdirTree("/deltric");
  const files = await Promise.all(
    [...SOURCES.map((f) => "py/" + f), "demo.py"].map(async (path) => {
      const response = await fetch(path);
      if (!response.ok) throw new Error(`Could not load ${path} (${response.status}). Run sync.sh.`);
      return [path.split("/").pop(), await response.text()];
    }),
  );
  for (const [name, text] of files) py.FS.writeFile("/deltric/" + name, text);
  py.runPython("import sys; sys.path.insert(0, '/deltric'); import demo");
  status("Warming up DelTriC…");
  py.runPython("demo.warm_up()");
  return py.pyimport("demo").run;
}

const ready = boot().then(
  (run) => { postMessage({ type: "ready" }); return run; },
  (error) => { postMessage({ type: "fatal", text: String(error.message || error) }); throw error; },
);

onmessage = async ({ data }) => {
  const run = await ready;
  const points = JSON.stringify(data.points);
  for (const { name, params } of data.algorithms) {
    const start = performance.now();
    const result = JSON.parse(run(name, points, JSON.stringify(params)));
    postMessage({ type: "result", id: data.id, name, ms: performance.now() - start, ...result });
  }
  postMessage({ type: "done", id: data.id });
};
