"""Download raw inputs, logging URL, UTC timestamp, size and SHA-256; warn if a hash differs from the paper's."""
import urllib.request, hashlib, datetime, csv
from pathlib import Path
RAW=Path(__file__).resolve().parents[1]/'data/raw'; LOG=RAW.parent/'download_log.csv'
rows=list(csv.reader(open(LOG)))
expected={r[0]:r[3] for r in rows if r and r[0].startswith('http') and 'NFHS' not in r[0]}
for url,sha in expected.items():
    f=RAW/url.rsplit('/',1)[1]
    if not f.exists():
        try: f.write_bytes(urllib.request.urlopen(url,timeout=120).read())
        except Exception as e: print('FAILED',url,e,'- download manually into data/raw/'); continue
        with open(LOG,'a') as h: csv.writer(h).writerow([url,datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),f.stat().st_size,hashlib.sha256(f.read_bytes()).hexdigest()])
    got=hashlib.sha256(f.read_bytes()).hexdigest()
    print(f.name,f.stat().st_size,'OK' if got==sha else 'HASH DIFFERS: '+got)
