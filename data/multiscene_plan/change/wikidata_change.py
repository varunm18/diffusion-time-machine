"""Wikidata change history for candidate scenes (SPARQL, batched; generic User-Agent).

Per QID: inception (P571), dissolved/demolished (P576), official opening (P1619), and every significant event
(P793) with its label and year (P585 point in time, else P580 start time). Writes wikidata_change.parquet (one row per
QID; events as 'year:label' joined by '|').

    python wikidata_change.py <qids.txt> <out_dir>
"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://query.wikidata.org/sparql"
UA = {"User-Agent": "research-data-client/0.1", "Accept": "application/sparql-results+json"}
QUERY = """
SELECT ?item ?inception ?dissolved ?opening ?eventLabel ?eventTime WHERE {
  VALUES ?item { %s }
  OPTIONAL { ?item wdt:P571 ?inception. }
  OPTIONAL { ?item wdt:P576 ?dissolved. }
  OPTIONAL { ?item wdt:P1619 ?opening. }
  OPTIONAL { ?item p:P793 ?st. ?st ps:P793 ?event.
             OPTIONAL { ?st pq:P585 ?t1. } OPTIONAL { ?st pq:P580 ?t2. }
             BIND(COALESCE(?t1, ?t2) AS ?eventTime) }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}"""


def year(v):
    """Year of a Wikidata time literal ('1931-05-01T00:00:00Z', '+1931-...', '-2560-...'), or None."""
    import re
    m = re.match(r"\s*([+-]?)(\d+)-", v or "")
    return (-1 if m.group(1) == "-" else 1) * int(m.group(2)) if m else None


def main():
    qids = [q.strip() for q in Path(sys.argv[1]).read_text().split() if q.strip().startswith("Q")]
    out = Path(sys.argv[2])
    rows = []
    for i in range(0, len(qids), 200):
        batch = qids[i:i + 200]
        for attempt in range(4):
            r = requests.post(URL, data={"query": QUERY % " ".join(f"wd:{q}" for q in batch)}, headers=UA, timeout=120)
            if r.status_code == 200:
                break
            time.sleep(10 * (attempt + 1))
        r.raise_for_status()
        for b in r.json()["results"]["bindings"]:
            g = lambda k: b.get(k, {}).get("value")
            rows.append({"qid": g("item").rsplit("/", 1)[-1], "inception": year(g("inception")) if g("inception") else None,
                         "dissolved": year(g("dissolved")) if g("dissolved") else None,
                         "opening": year(g("opening")) if g("opening") else None,
                         "event": g("eventLabel"), "event_year": year(g("eventTime")) if g("eventTime") else None})
        print(f"{i + len(batch)}/{len(qids)}", flush=True)
        time.sleep(1.0)
    df = pd.DataFrame(rows)
    df.to_parquet(out / "wikidata_change_raw.parquet", index=False)
    agg = df.groupby("qid").agg(inception=("inception", "min"), dissolved=("dissolved", "min"), opening=("opening", "min"))
    ev = df[df.event.map(lambda v: isinstance(v, str))].drop_duplicates(["qid", "event", "event_year"])
    ev = ev.assign(e=[f"{'' if pd.isna(y) else int(y)}:{e}" for y, e in zip(ev.event_year, ev.event)])
    agg = agg.join(ev.groupby("qid")["e"].agg(lambda s: "|".join(map(str, s))).rename("events"))
    agg.reset_index().to_parquet(out / "wikidata_change.parquet", index=False)
    print(len(agg), "items;", agg.events.notna().sum(), "with events")


if __name__ == "__main__":
    main()
