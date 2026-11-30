#!/bin/bash
set -e
sed -i '/addFreeDimensionOverrideByName/d' app/src/main/java/app/pixverseclean/MiGan.kt
python3 - <<'PY'
p = "app/src/main/assets/migan_pipeline_v2.onnx"
def rv(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1; r |= (c & 127) << s; s += 7
        if c < 128: return r, i
def wv(n):
    o = bytearray()
    while True:
        c = n & 127; n >>= 7
        if n: o.append(c | 128)
        else: o.append(c); return bytes(o)
def fields(b):
    i = 0
    while i < len(b):
        st = i; t, i = rv(b, i); f, w = t >> 3, t & 7
        if w == 0: v, i = rv(b, i); yield f, v, b[st:i]
        elif w == 2: l, i = rv(b, i); yield f, b[i:i+l], b[st:i+l]; i += l
        elif w == 1: yield f, b[i:i+8], b[st:i+8]; i += 8
        elif w == 5: yield f, b[i:i+4], b[st:i+4]; i += 4
        else: raise Exception(w)
ld = lambda f, x: wv(f << 3 | 2) + wv(len(x)) + x
vi = lambda f, n: wv(f << 3) + wv(n)
def fix(b, dims):
    name = elem = None
    for f, v, raw in fields(b):
        if f == 1: name = raw
        if f == 2:
            for f2, v2, _ in fields(v):
                if f2 == 1:
                    for f3, v3, _ in fields(v2):
                        if f3 == 1: elem = v3
    shape = b"".join(ld(1, vi(1, d)) for d in dims)
    return name + ld(2, ld(1, vi(1, elem) + ld(2, shape)))
sh = {b"image": [1, 3, 512, 512], b"mask": [1, 1, 512, 512]}
src = open(p, "rb").read(); out = bytearray()
for f, v, raw in fields(src):
    if f == 7:
        g = bytearray()
        for f2, v2, raw2 in fields(v):
            if f2 == 13: continue
            if f2 in (11, 12):
                nm = [x for x in fields(v2) if x[0] == 1][0][1]
                g += ld(f2, fix(v2, sh.get(nm, [1, 3, 512, 512])))
            else: g += raw2
        out += ld(7, bytes(g))
    else: out += raw
open(p, "wb").write(out)
print("model -> 512x512 OK")
PY
git add -A && git commit -m "Sửa lỗi build MI-GAN" && git push
