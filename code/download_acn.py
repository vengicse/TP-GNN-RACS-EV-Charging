"""Download ACN-Data sessions (Caltech, JPL) from the public API (https://ev.caltech.edu/dataset)
using the public DEMO_TOKEN documented by acnportal. Pages are fetched in parallel.
Output: data/acn_<site>.json (raw session records, userInputs dropped)."""
import base64, json, sys, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
OUT = Path(__file__).resolve().parent.parent / "data"
HDR = {"Authorization": "Basic " + base64.b64encode(b"DEMO_TOKEN:").decode()}
WHERE = 'connectionTime>="Wed, 1 Aug 2018 00:00:00 GMT" and connectionTime<="Mon, 2 Mar 2020 00:00:00 GMT"'
def get(url):
    for k in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=120) as r:
                return json.load(r)
        except Exception as e:
            time.sleep(3 + 3 * k)
    raise RuntimeError(url)
for site in sys.argv[1:] or ["caltech", "jpl"]:
    base = f"https://ev.caltech.edu/api/v1/sessions/{site}?where={urllib.parse.quote(WHERE)}&max_results=100&page="
    d = get(base + "1"); total = d["_meta"]["total"]; npg = (total + 99) // 100
    print(site, "total", total, "pages", npg, flush=True)
    with ThreadPoolExecutor(12) as ex:
        pages = list(ex.map(lambda p: get(base + str(p))["_items"], range(2, npg + 1)))
    items = d["_items"] + [x for p in pages for x in p]
    for it in items: it.pop("userInputs", None)
    assert len({i["_id"] for i in items}) == total, (len(items), total)
    (OUT / f"acn_{site}.json").write_text(json.dumps(items))
    print(site, "saved", len(items), flush=True)
