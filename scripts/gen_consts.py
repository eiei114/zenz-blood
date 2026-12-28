#!/usr/bin/env python3
# Generates src/consts.blood (tensor table, offsets, sizes) from model.gguf.
import struct, re
from pathlib import Path

P = Path(__file__).resolve().parent.parent
b = (P / 'model.gguf').read_bytes()


def is_used(name):
    if '.attn_k.' in name or '.attn_q.' in name or '.attn_v.' in name:
        return False
    if '.ffn_gate.weight' in name or '.ffn_up.weight' in name:
        return False
    if '.ffn_gate_exps.' in name or '.ffn_up_exps.' in name:
        return False
    return True


def u32(p): return struct.unpack_from('<I', b, p)[0]
def u64(p): return struct.unpack_from('<Q', b, p)[0]
def rstr(p):
    n = u64(p)
    return b[p + 8:p + 8 + n].decode(), p + 8 + n


nt = u64(8)
nkv = u64(16)
p = 24


def skip(p, typ):
    if typ == 8:
        n = u64(p)
        return p + 8 + n
    if typ == 9:
        et = u32(p)
        cnt = u64(p + 4)
        q = p + 12
        for _ in range(cnt):
            q = skip(q, et)
        return q
    return p + {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}[typ]


for _ in range(nkv):
    k, p = rstr(p)
    typ = u32(p)
    p += 4
    p = skip(p, typ)

gtypes = {}
gdims = {}
tensor_order = []
for _ in range(nt):
    name, p = rstr(p)
    nd = u32(p)
    p += 4
    dims = [u64(p + 8 * i) for i in range(nd)]
    p += 8 * nd
    typ = u32(p)
    p += 4
    off = u64(p)
    p += 8
    gtypes[name] = typ
    gdims[name] = dims
    tensor_order.append(name)

used = set(name for name in tensor_order if is_used(name))
assert len(used) == 91, len(used)

def count_of(name):
    n = 1
    for d in gdims[name]:
        n *= d
    return n

f_scales = sum(count_of(name) // 32 for name in used if gtypes[name] == 8)
q_off = 0
s_off = 0
f_off = f_scales
slotinfo = []
for name in tensor_order:
    typ = gtypes[name]
    dims = gdims[name]
    count = 1
    for d in dims:
        count *= d
    kind = 4
    q = s = f = 0
    if name in used:
        if typ == 8:
            kind, q, s = 0, q_off, s_off
            q_off += count
            s_off += count // 32
        elif typ == 0:
            kind, f = 1, f_off
            f_off += count
        elif typ == 1:
            if 'engram_table' in name:
                kind = 3
            else:
                kind, f = 2, f_off
                f_off += count
        else:
            raise ValueError((name, typ))
    if typ == 0:
        need = count * 4
    elif typ == 1:
        need = count * 2
    elif typ == 8:
        assert count % 32 == 0
        need = (count // 32) * 34
    else:
        raise ValueError((name, typ))
    d0 = dims[0] if len(dims) > 0 else 0
    d1 = dims[1] if len(dims) > 1 else 0
    d2 = dims[2] if len(dims) > 2 else 0
    slotinfo.append((count, kind, q, s, f, typ, len(dims), d0, d1, d2, need))

F_ROPE = f_off
ENGRAM_OFF_F = F_ROPE + 8192
F_LEN = ENGRAM_OFF_F + 8

lines = []
lines.append('namespace mochi_zenz')
lines.append('')
lines.append(f'const Q_LEN: u64 = {q_off}')
lines.append(f'const F_SCALES: u64 = {f_scales}')
lines.append(f'const F_LEN: u64 = {F_LEN}')
lines.append(f'const F_ROPE: u64 = {F_ROPE}')
lines.append(f'const ENGRAM_OFF_F: u64 = {ENGRAM_OFF_F}')
lines.append(f'const N_SLOTS: u64 = {len(tensor_order)}')
lines.append('const SC_GU: u64 = 1144832')
lines.append('const SCRATCH_LEN: u64 = 1406976')
lines.append('')
# layer arrays
names = ['AN_NORM', 'FFN_NORM', 'ATTN_RW', 'ATTN_RB', 'FFN_RW', 'FFN_RB', 'QKV_Q', 'QKV_S',
         'AOUT_Q', 'AOUT_S', 'GU_Q', 'GU_S', 'DN_Q', 'DN_S', 'GATEINP']
vals = {k: [] for k in names}
slotmap = {name: (info[0], info[1], info[2], info[3], info[4]) for name, info in zip(tensor_order, slotinfo)}
for i in range(8):
    def add(key, n, idx):
        vals[key].append(slotmap[n][idx])
    add('AN_NORM', f'blk.{i}.attn_norm.weight', 4)
    add('FFN_NORM', f'blk.{i}.ffn_norm.weight', 4)
    add('ATTN_RW', f'blk.{i}.hc_attn_router.weight', 4)
    add('ATTN_RB', f'blk.{i}.hc_attn_router.bias', 4)
    add('FFN_RW', f'blk.{i}.hc_ffn_router.weight', 4)
    add('FFN_RB', f'blk.{i}.hc_ffn_router.bias', 4)
    add('QKV_Q', f'blk.{i}.attn_qkv.weight', 2)
    add('QKV_S', f'blk.{i}.attn_qkv.weight', 3)
    add('AOUT_Q', f'blk.{i}.attn_output.weight', 2)
    add('AOUT_S', f'blk.{i}.attn_output.weight', 3)
    if i in (3, 5, 7):
        add('GU_Q', f'blk.{i}.ffn_gate_up_exps.weight', 2)
        add('GU_S', f'blk.{i}.ffn_gate_up_exps.weight', 3)
        add('DN_Q', f'blk.{i}.ffn_down_exps.weight', 2)
        add('DN_S', f'blk.{i}.ffn_down_exps.weight', 3)
        add('GATEINP', f'blk.{i}.ffn_gate_inp.weight', 4)
    else:
        add('GU_Q', f'blk.{i}.ffn_gate_up.weight', 2)
        add('GU_S', f'blk.{i}.ffn_gate_up.weight', 3)
        add('DN_Q', f'blk.{i}.ffn_down.weight', 2)
        add('DN_S', f'blk.{i}.ffn_down.weight', 3)
        vals['GATEINP'].append(0)
for k in names:
    lines.append(f'const {k}: [u64; 8] = [' + ', '.join(str(x) for x in vals[k]) + ']')
lines.append(f'const F_OUT_NORM: u64 = {slotmap["output_norm.weight"][4]}')
lines.append(f'const F_ENG_Q: u64 = {slotmap["blk.1.engram_query.weight"][4]}')
lines.append(f'const F_ENG_K: u64 = {slotmap["blk.1.engram_key.weight"][4]}')
lines.append(f'const F_ENG_V: u64 = {slotmap["blk.1.engram_value.weight"][4]}')
engram_slots = [i for i, name in enumerate(tensor_order) if 'engram_table' in name]
lines.append('const ENGRAM_SLOTS: [u64; 3] = [' + ', '.join(str(x) for x in engram_slots) + ']')
lines.append('')
# scratch offsets
SC_KV = 0
SC_RES = 262144
SC_HIDDEN = 524288
SC_WRITE = 589824
SC_NORM = 590848
SC_QKV = 656384
SC_ATT = 754688
SC_AOUT = 820224
SC_BRANCH = 885760
SC_ACT = 951296
SC_QA_SCALE = 1082368
SC_TMP = 1119232
SC_TOKS = 1123328
SC_TOK_LIST = 1123584
SC_ARGMAX = 1123840
SC_ATT_SCORES = 1124608
for k, v in [('SC_KV', SC_KV), ('SC_RES', SC_RES), ('SC_HIDDEN', SC_HIDDEN), ('SC_WRITE', SC_WRITE),
             ('SC_NORM', SC_NORM), ('SC_QKV', SC_QKV), ('SC_ATT', SC_ATT), ('SC_AOUT', SC_AOUT),
             ('SC_BRANCH', SC_BRANCH), ('SC_ACT', SC_ACT), ('SC_QA_SCALE', SC_QA_SCALE),
             ('SC_TMP', SC_TMP), ('SC_TOKS', SC_TOKS), ('SC_TOK_LIST', SC_TOK_LIST), ('SC_ARGMAX', SC_ARGMAX), ('SC_ATT_SCORES', SC_ATT_SCORES)]:
    lines.append(f'const {k}: u64 = {v}')
lines.append('const TMP_ENG_MEM: u64 = 0')
lines.append('const TMP_ENG_Q: u64 = 64')
lines.append('const TMP_ENG_K: u64 = 96')
lines.append('const TMP_ENG_V: u64 = 128')
lines.append('const TMP_FINAL_H: u64 = 384')
lines.append('const TMP_FINAL_N: u64 = 640')
lines.append('const TMP_SCORES: u64 = 896')
lines.append('const TMP_GATES: u64 = 1152')
lines.append('')
# v layout
lines.append('const V_MAGIC: u32 = 1414688602')
lines.append('const V_HASH_OFF: u64 = 16')
lines.append('const V_HASH_SLOTS: u64 = 16384')
lines.append('const V_HASH_MASK: u64 = 16383')
lines.append('const V_TOK_META: u64 = 65552')
lines.append('const V_TOK_BLOB: u64 = 71552')
lines.append('const V_LEN: u64 = 75776')
lines.append('const MAX_TOKEN_LEN: u64 = 5')
lines.append('')
# slot arrays
for arrname, idx in [('SLOT_COUNT', 0), ('SLOT_KIND', 1), ('SLOT_Q', 2), ('SLOT_S', 3), ('SLOT_F', 4),
                     ('SLOT_TYPE', 5), ('SLOT_ND', 6), ('SLOT_D0', 7), ('SLOT_D1', 8), ('SLOT_D2', 9),
                     ('SLOT_BYTES', 10)]:
    arr = [x[idx] for x in slotinfo]
    lines.append(f'const {arrname}: [u64; {len(slotinfo)}] = [' + ', '.join(str(x) for x in arr) + ']')
lines.append('')
# CP2BYTE


def cp_for(byte):
    if 33 <= byte <= 126 or 161 <= byte <= 172 or 174 <= byte <= 255:
        return byte
    n = 0
    for x in range(byte):
        if not (33 <= x <= 126 or 161 <= x <= 172 or 174 <= x <= 255):
            n += 1
    return 256 + n


cp2byte = [0] * 324
for byte in range(256):
    cp2byte[cp_for(byte)] = byte
lines.append('const CP2BYTE: [u8; 324] = [' + ', '.join(str(x) for x in cp2byte) + ']')
lines.append('')
# tensor_slot if chain
lines.append('fn bytes_eq_str(b: [u8], s: str) -> bool {')
lines.append('    if b.len() != s.len() { return false }')
lines.append('    let i: u64 = 0')
lines.append('    while i < b.len() {')
lines.append('        if b[i] != s.byte(i) { return false }')
lines.append('        i += 1')
lines.append('    }')
lines.append('    return true')
lines.append('}')
lines.append('')
lines.append('fn tensor_slot(name: [u8]) -> i64 {')
for i, name in enumerate(tensor_order):
    lines.append(f'    if bytes_eq_str(name, "{name}") {{ return {i} }}')
lines.append('    return -1')
lines.append('}')
lines.append('')
(P / 'src/consts.blood').write_text(
    '// Generated by scripts/gen_consts.py -- do not edit by hand.\n' + '\n'.join(lines) + '\n')
print('wrote consts', len(lines), 'lines', 'N_SLOTS', len(tensor_order),
      'F_LEN', F_LEN, 'F_ROPE', F_ROPE, 'ENGRAM_OFF_F', ENGRAM_OFF_F)
