from pathlib import Path
import urllib.request as web, hashlib, sys
ROOT=Path(__file__).resolve().parent
def fetch(file):
    manifest=(ROOT/'source/02_Experiments/baselines/SHA256SUMS').read_text('utf8')
    expected={Path(p).name:d for d,p in (row.split() for row in manifest.splitlines() if row.strip())}
    url=('https://huggingface.co/datasets/pkr7098/time-series-forecasting-datasets/resolve/main/' if file=='weather.csv' else 'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/')+file
    (ROOT/'dataset').mkdir(exist_ok=True)
    target=ROOT/'dataset'/file
    data=target.read_bytes() if target.exists() else web.urlopen(web.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=45).read()
    digest=hashlib.sha256(data).hexdigest()
    print(file,len(data),digest,len(data.splitlines())-1)
    assert digest==expected[file],expected[file]
    if not target.exists(): target.write_bytes(data)
    assert target.read_bytes()==data
    print(url)
if __name__=='__main__':
    for name in sys.argv[1:]: fetch(name)
