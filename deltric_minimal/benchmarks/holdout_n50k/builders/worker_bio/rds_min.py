"""Minimal R serialization (XDR, v2/v3) reader for .rda files (xz/gzip). Handles
ALTREP compact sequences and wrappers. Enough for ExpressionSet (S4) objects."""
import lzma, gzip, bz2, struct, sys
import numpy as np

class Sym(str): pass
class PList(list): pass            # list of (tag, car)
class RNull: pass
NULL = RNull()

class Reader:
    def __init__(self, buf):
        self.b = buf; self.p = 0; self.refs = []
    def i32(self):
        v = struct.unpack_from(">i", self.b, self.p)[0]; self.p += 4; return v
    def f64s(self, n):
        a = np.frombuffer(self.b, dtype=">f8", count=n, offset=self.p).astype(np.float64)
        self.p += 8 * n; return a
    def bytes_(self, n):
        s = self.b[self.p:self.p + n]; self.p += n; return s
    def length(self):
        n = self.i32()
        if n == -1:
            hi = self.i32(); lo = self.i32(); return (hi << 32) + lo
        return n
    def strvec(self):
        assert self.i32() == 0
        n = self.i32()
        return [self.item() for _ in range(n)]
    def attrs_if(self, flags):
        return self.item() if (flags >> 9) & 1 else NULL

    def item(self):
        flags = self.i32()
        t = flags & 0xFF
        has_attr = (flags >> 9) & 1
        has_tag = (flags >> 10) & 1
        if t == 254: return NULL
        if t in (242, 241, 253, 252, 251, 250): return ("special", t)
        if t == 255:  # REFSXP
            idx = flags >> 8
            if idx == 0: idx = self.i32()
            return self.refs[idx - 1]
        if t == 247:  # PERSISTSXP
            v = self.strvec(); self.refs.append(v); return v
        if t == 1:    # SYMSXP
            name = self.item()
            s = Sym(name if isinstance(name, str) else "?")
            self.refs.append(s); return s
        if t in (248, 249):  # PACKAGE / NAMESPACE
            v = self.strvec(); self.refs.append(("ns", v)); return ("ns", v)
        if t == 4:    # ENVSXP
            locked = self.i32()
            env = {"__env__": True}
            self.refs.append(env)
            enclos = self.item(); frame = self.item(); hashtab = self.item(); attrib = self.item()
            env["frame"] = frame; env["hashtab"] = hashtab; env["attrib"] = attrib
            return env
        if t in (2, 6, 3, 5, 17):  # LIST, LANG, CLO, PROM, DOT
            attr = self.item() if has_attr else NULL
            tag = self.item() if has_tag else NULL
            car = self.item(); cdr = self.item()
            out = PList([(tag if isinstance(tag, Sym) else None, car)])
            if isinstance(cdr, PList): out.extend(cdr)
            return out
        if t in (7, 8):  # SPECIAL/BUILTIN
            n = self.i32(); self.p += n; return ("builtin", t)
        if t == 9:    # CHARSXP
            n = self.i32()
            if n == -1: return None
            return self.bytes_(n).decode("utf-8", "replace")
        if t == 10:   # LGL
            n = self.length(); a = np.frombuffer(self.b, ">i4", n, self.p); self.p += 4 * n
            v = a.copy(); r = v
        elif t == 13: # INT
            n = self.length(); r = np.frombuffer(self.b, ">i4", n, self.p).astype(np.int64); self.p += 4 * n
        elif t == 14: # REAL
            n = self.length(); r = self.f64s(n)
        elif t == 15:
            n = self.length(); r = np.zeros(n); self.p += 16 * n
        elif t == 16: # STR
            n = self.length(); r = np.array([self.item() for _ in range(n)], dtype=object)
        elif t in (19, 20):  # VEC, EXPR
            n = self.length(); r = [self.item() for _ in range(n)]
        elif t == 24: # RAW
            n = self.length(); r = self.bytes_(n)
        elif t == 25: # S4
            r = {"__s4__": True}
        elif t == 238:  # ALTREP
            info = self.item(); state = self.item(); attr = self.item()
            cls = info[0][1] if isinstance(info, PList) and info else None
            cname = str(cls)
            if cname in ("compact_intseq", "compact_realseq"):
                n, n1, inc = [float(x) for x in np.asarray(state, dtype=float)[:3]] if not isinstance(state, PList) else (0, 0, 0)
                n = int(n); vals = n1 + inc * np.arange(n)
                r = vals.astype(np.int64) if cname == "compact_intseq" else vals
            elif cname.startswith("wrap_"):
                r = state[0][1] if isinstance(state, PList) else state[0]
                if isinstance(r, list) and r and isinstance(r[0], tuple): r = r[0][1]
            else:
                raise ValueError("unsupported ALTREP " + cname)
            self.attrs_consumed = attr
            return self._with_attr(r, attr)
        else:
            raise ValueError(f"unsupported SEXPTYPE {t} at {self.p}")
        attr = self.attrs_if(flags) if has_attr else NULL
        return self._with_attr(r, attr)

    def _with_attr(self, r, attr):
        if isinstance(r, np.ndarray) or isinstance(r, (list, bytes)):
            if isinstance(attr, PList):
                d = {}
                for tag, car in attr:
                    if tag: d[str(tag)] = car
                if isinstance(r, np.ndarray) and "dim" in d:
                    r = {"__arr__": r, "dim": [int(x) for x in np.asarray(d["dim"])]}
                elif isinstance(r, np.ndarray):
                    r = {"__vec__": r, "attr": d}
                else:
                    r = {"__list__": r, "attr": d}
            return r
        if isinstance(r, dict) and r.get("__s4__"):
            r["attr"] = {str(t): c for t, c in (attr or [])} if isinstance(attr, PList) else {}
        return r

def read_rda(path):
    raw = open(path, "rb").read()
    if raw[:6] == b"\xfd7zXZ\x00": raw = lzma.decompress(raw)
    elif raw[:2] == b"\x1f\x8b": raw = gzip.decompress(raw)
    elif raw[:3] == b"BZh": raw = bz2.decompress(raw)
    assert raw[:5] in (b"RDX3\n", b"RDX2\n"), raw[:5]
    rd = Reader(raw); rd.p = 5
    fmt = raw[rd.p:rd.p + 2]; rd.p += 2  # 'X\n'
    version = rd.i32(); rd.i32(); rd.i32()
    if version == 3:
        n = rd.i32(); rd.p += n
    out = {}
    while rd.p < len(raw):
        # top-level: pairlist of (name, value)
        name_val = rd.item()
        if isinstance(name_val, PList):
            for tag, car in name_val: out[str(tag)] = car
        else:
            out.setdefault("_", []).append(name_val)
    return out

def find_frame(env, want=None):
    res = {}
    def walk(pl):
        if isinstance(pl, PList):
            for tag, car in pl:
                if tag: res[str(tag)] = car
    walk(env.get("frame"))
    ht = env.get("hashtab")
    if isinstance(ht, dict) and "__vec__" in ht: pass
    buckets = ht["__list__"] if isinstance(ht, dict) and "__list__" in ht else (ht if isinstance(ht, list) else [])
    for bucket in buckets: walk(bucket)
    return res

if __name__ == "__main__":
    obj = read_rda(sys.argv[1])
    def show(x, depth=0, key=""):
        pad = "  " * depth
        if isinstance(x, dict) and "__s4__" in x:
            print(pad + key + " <S4>")
            for k, v in x.get("attr", {}).items(): show(v, depth + 1, "@" + k)
        elif isinstance(x, dict) and "__env__" in x:
            print(pad + key + " <env>")
            for k, v in find_frame(x).items(): show(v, depth + 1, k)
        elif isinstance(x, dict) and "__arr__" in x:
            print(pad + f"{key} array {x['dim']} {x['__arr__'].dtype}")
        elif isinstance(x, dict) and "__vec__" in x:
            print(pad + f"{key} vec n={len(x['__vec__'])} attr={list(x['attr'].keys())}")
        elif isinstance(x, dict) and "__list__" in x:
            print(pad + f"{key} list n={len(x['__list__'])} attr={list(x['attr'].keys())}")
        elif isinstance(x, PList):
            print(pad + f"{key} pairlist n={len(x)}")
        else:
            print(pad + f"{key} {type(x).__name__} {str(x)[:80]}")
    for k, v in obj.items(): show(v, 0, k)
