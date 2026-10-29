"""Resumable keyset-paginated Socrata CSV export.
usage: python -I socrata_pull.py <host> <dataset_id> <out_dir> [page_size]
Writes out_dir/parts/part_%07d.csv (each with header), state in out_dir/state.json.
"""
import csv, io, json, os, socket, sys, time, urllib.parse, urllib.request, urllib.error

host, did, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
page = int(sys.argv[4]) if len(sys.argv) > 4 else 50000
parts = os.path.join(out_dir, "parts")
os.makedirs(parts, exist_ok=True)
state_path = os.path.join(out_dir, "state.json")
state = json.load(open(state_path)) if os.path.exists(state_path) else {"part": 0, "last_id": None, "rows": 0, "done": False}
base = f"https://{host}/resource/{did}.csv"
UA = {"User-Agent": "Mozilla/5.0 deltric-data-hunt"}

def fetch(params):
    url = base + "?" + urllib.parse.urlencode(params)
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read().decode("utf-8")
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ConnectionError, socket.timeout, OSError) as e:
            wait = min(300, 5 * 2 ** attempt)
            print(f"retry {attempt} after {e!r}; sleep {wait}", flush=True)
            time.sleep(wait)
    raise RuntimeError("giving up")

while not state["done"]:
    params = {"$select": ":*,*", "$order": ":id", "$limit": page}
    if state["last_id"] is not None:
        params["$where"] = f":id > '{state['last_id']}'"
    txt = fetch(params)
    rows = list(csv.reader(io.StringIO(txt)))
    if len(rows) <= 1:
        state["done"] = True
    else:
        # last :id is the first column of last record
        state["last_id"] = rows[-1][0]
        pth = os.path.join(parts, f"part_{state['part']:07d}.csv")
        with open(pth + ".tmp", "w", newline="") as f:
            f.write(txt)
        os.replace(pth + ".tmp", pth)
        state["part"] += 1
        state["rows"] += len(rows) - 1
        if len(rows) - 1 < page:
            state["done"] = True
    json.dump(state, open(state_path + ".tmp", "w"))
    os.replace(state_path + ".tmp", state_path)
    if state["part"] % 20 == 0 or state["done"]:
        print(f"part={state['part']} rows={state['rows']} last={state['last_id']} done={state['done']}", flush=True)
    time.sleep(0.2)
print("FINISHED", state, flush=True)
