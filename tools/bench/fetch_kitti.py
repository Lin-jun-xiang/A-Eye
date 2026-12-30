"""從 KITTI Tracking 只取評測需要的幀（用 HTTP Range 讀遠端 zip，不必下載 15GB）。

用法： python tools/bench/fetch_kitti.py <輸出目錄>
KITTI 授權為 CC BY-NC-SA 3.0，影像不進 repo。
"""
import collections, io, json, os, struct, sys, urllib.parse, urllib.request, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor

BASE = 'https://s3.eu-central-1.amazonaws.com/avg-kitti/'
IMG = BASE + 'data_tracking_image_2.zip'
OUT = sys.argv[1]
# (split, 序列, 起, 迄)：自車全程靜止、前車也沒有起步的真實片段 → 任何「起步」都是誤報
REAL = [('training', '0020', 804, 836), ('training', '0006', 0, 180), ('training', '0019', 618, 705),
        ('testing', '0010', 0, 190), ('testing', '0015', 375, 629), ('testing', '0001', 0, 146),
        ('testing', '0017', 0, 304)]
# 有清楚前車車尾的底圖（半合成正例/負例用）
STILLS = [('0020', 830), ('0020', 804)]


def rng(a, b):
    r = urllib.request.Request(IMG, headers={'Range': f'bytes={a}-{b}'})
    return urllib.request.urlopen(r, timeout=60).read()


def index():
    size = int(urllib.request.urlopen(urllib.request.Request(IMG, method='HEAD')).headers['Content-Length'])
    t = rng(size - 200, size - 1)
    j = t.rfind(b'PK\x06\x07')
    off = struct.unpack('<Q', t[j + 8:j + 16])[0]
    cs, co = struct.unpack('<QQ', rng(off, off + 55)[40:56])
    cd, p, idx = rng(co, co + cs - 1), 0, {}
    while cd[p:p + 4] == b'PK\x01\x02':
        method, = struct.unpack('<H', cd[p + 10:p + 12])
        csz, usz = struct.unpack('<II', cd[p + 20:p + 28])
        nl, xl, cl = struct.unpack('<HHH', cd[p + 28:p + 34])
        lo, = struct.unpack('<I', cd[p + 42:p + 46])
        x, q = cd[p + 46 + nl:p + 46 + nl + xl], 0
        while q < len(x):
            h, l = struct.unpack('<HH', x[q:q + 4])
            if h == 1:
                v = list(struct.unpack('<%dQ' % (l // 8), x[q + 4:q + 4 + l // 8 * 8]))
                if usz == 0xffffffff: usz = v.pop(0)
                if csz == 0xffffffff: csz = v.pop(0)
                if lo == 0xffffffff: lo = v.pop(0)
            q += 4 + l
        idx[cd[p + 46:p + 46 + nl].decode()] = (lo, csz, method)
        p += 46 + nl + xl + cl
    return idx


def get(job):
    (lo, cs, method), path = job
    if os.path.exists(path): return
    b = rng(lo, lo + cs + 400)
    nl, xl = struct.unpack('<HH', b[26:30])
    d = b[30 + nl + xl:30 + nl + xl + cs]
    with open(path, 'wb') as f: f.write(zlib.decompress(d, -15) if method == 8 else d)


def stills(labels):
    """挑有前車車尾的幀，連同所有車的框與距離寫成 stills.json"""
    out = []
    for n in sorted({x[:4] for x in labels.namelist() for x in [x.split('/')[-1]] if x.endswith('.txt')}):
        by = collections.defaultdict(list)
        for line in labels.read(f'training/label_02/{n}.txt').decode().splitlines():
            q = line.split()
            if q[2] in ('Car', 'Van', 'Truck'):
                by[int(q[0])].append(dict(box=[float(v) for v in q[6:10]], trunc=float(q[3]), occ=int(float(q[4])),
                                          x=float(q[13]), z=float(q[15]), ry=float(q[16])))
        good = []
        for f, cs in by.items():
            lead = [c for c in cs if abs(c['x']) < 1.2 and 4 < c['z'] < 16 and c['occ'] == 0 and c['trunc'] < .1
                    and abs(abs(c['ry']) - 1.57) < .15]
            if lead:
                l = min(lead, key=lambda c: c['z'])
                if not any(c['z'] < l['z'] and abs(c['x']) < 1.5 for c in cs if c is not l): good.append((f, l, cs))
        if (n, 830) in STILLS: good = [g for g in good if g[0] == 830] or good
        step = max(1, len(good) // 2)
        for f, l, cs in good[::step][:2]:
            out.append(dict(seq=n, frame=f, lead=l, cars=[c for c in cs if c is not l and c['z'] > 3]))
    return out


def cabin():
    """車內前景照片（Wikimedia Commons，皆為 CC BY 4.0）"""
    os.makedirs(f'{OUT}/cabin', exist_ok=True)
    for i, t in enumerate(['Volkswagen Passat (B8) \u2013 cockpit and steering wheel (interior).jpg',
                           'Driver\u2019s cockpit of a Toyota Yaris GR Sport, showing the steering wheel, '
                           'digital instrument cluster, and infotainment screen.jpg']):
        u = 'https://commons.wikimedia.org/wiki/Special:FilePath/' + urllib.parse.quote(t) + '?width=960'
        r = urllib.request.Request(u, headers={'User-Agent': 'bench-fetch/1.0'})
        with open(f'{OUT}/cabin/{i}.jpg', 'wb') as f: f.write(urllib.request.urlopen(r, timeout=30).read())


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    labels = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(BASE + 'data_tracking_label_2.zip').read()))
    st = stills(labels)
    json.dump(st, open(f'{OUT}/stills.json', 'w'))
    cabin()
    want = [('training', s['seq'], s['frame']) for s in st]
    for sp, seq, a, b in REAL: want += [(sp, seq, f) for f in range(a, b + 1)]
    idx, jobs = index(), []
    for sp, seq, f in want:
        os.makedirs(f'{OUT}/{sp}_{seq}', exist_ok=True)
        jobs.append((idx[f'{sp}/image_02/{seq}/{f:06d}.png'], f'{OUT}/{sp}_{seq}/{f:06d}.png'))
    with ThreadPoolExecutor(24) as ex: list(ex.map(get, jobs))
    print(f'{len(st)} 張底圖、{len(jobs)} 幀')
