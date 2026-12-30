# NVFP4 SFB recording v1

[Readme](../README.md) · [中文](../README.zh-CN.md) · [Example](../examples/good.json)

Supply one UTF-8 JSON object with exactly these keys. Integers are JSON integers. Encode each byte buffer as a continuous string of lowercase hex in memory order with no prefix. Keep all zero bytes. The file limit is 4 MiB. Duplicate members, floating-point numbers and non-finite numbers are rejected.

Let G = K / 16, R = 128 × ceil(N / 128), C = 4 × ceil(G / 4), T = B × R × C, and H = B × N × G.

| Key | Meaning |
|---|---|
| `format` | Literal string `nvfp4-sfb-v1` |
| `batches` | Positive B, up to 8 |
| `rows` | Positive N, up to 1,024 |
| `k` | Positive K, multiple of 16, up to 512 |
| `source` | H bytes of unswizzled scales in contiguous B, N, G order |
| `packed` | T bytes from the producer, in physical order, T ≤ 4,096 |
| `owners` | T little-endian uint16 tags in producer physical order |
| `offsets` | T little-endian uint16 addresses observed in consumer query order B, R, C |
| `qdata` | 8 × H bytes of row-major FP4 weights shared at both ends. The even K coordinate occupies the low nibble |

Only finite, nonnegative E4M3 scale codes 0 through 126 are supported. Each FP4 byte contains two E2M1 nibbles. The profile omits any secondary, per-tensor scale.

## Export instructions

1. Save the quantized payload and plain scale matrix. Save your producer's packed scale bytes separately. If the payload changes in transit, use a payload validator before applying this profile.
2. Run the same producer permutation on tags 1 through H in place of the scales. Tag `1 + (b*N + row)*G + group` identifies a live group, and 0 marks padding. Record all resulting tags. For the pinned TorchAO path the operation is layout-only and the capture additionally checks that each tag recovers the corresponding scale value.
3. Record the actual reader offsets in bytes. Query one address per padded coordinate, with the group axis fastest. Verify each of its 16 lanes uses that same address before compressing to a single offset. The supplied adapter uses `tile_atom_to_shape_SFB` for problem dimensions `(128, N, K, B)`. The first dimension does not affect operand B.
4. Use `python3 -S scripts/verify.py trace.json --write Trace.lean` with a fresh path. An address outside 0…T−1 or tag outside 0…H is malformed evidence and exits 2. An in-range address or tag assigned to the wrong group is a refutable contract violation and exits 1.

In a 512-byte tile, row 0 starts at byte 0, row 32 at byte 4, row 64 at byte 8, and row 96 at byte 12. The next 128 rows occupy a new tile row. For separate matrices, each new batch starts at a multiple of R × C bytes. The exact receiver contract is

```text
tile = (b * (R / 128) + row / 128) * (C / 4) + group / 4
slot = tile * 512 + (row % 32) * 16 + ((row / 32) % 4) * 4 + group % 4
```

Use integer division in this formula. The contract requires zero padding. An alternate ABI that leaves padding unspecified needs an adapted contract even when every live value is correct.

## Reading diagnostics

`wrongAddresses` includes every padded and live query. `wrongLiveOwners` counts live queries with a mismatched tag. `badPadding` counts padded queries violating any condition. These counts can overlap. `flatOwners` means all live tags were found at their flat-swizzle positions, a condition that by itself ignores any extra occurrences. The first failing live and padded coordinates are reported independently. The coefficient probe uses a single column and integer ticks of 2⁻¹⁰. With all-zero nibbles a record can fail the identity check without changing any decoded coefficient.

The kernel checks all physical slots on acceptance. On rejection it proves the negated contract and replays the affected-byte witnesses and changed-scale count. When `balancedWordHex` is present, the certificate additionally checks that the affected groups share the indicated eight-byte FP4 pattern, proves its zero sum, and derives the exact coefficient-change count for the entire input. A missing balance witness means the shortcut was not used.

## 中文记录约定

上表中的五段缓冲区均按物理内存顺序写成小写十六进制字符串，保留首尾的零，不带前缀。`source` 按矩阵、行、缩放组连续存放，每组覆盖 16 个 K 列。`packed` 是写入端的实际缩放表。`owners` 是用编号 1 到 H 替换有效缩放值、填充写 0 后执行同一重排得到的标签表。`offsets` 按补齐后的矩阵、行、组顺序记录读取端字节地址，每个组先核对 16 个位置使用同一地址。后两张表均以小端 16 位无符号整数保存。`qdata` 是两端共用的行优先 FP4 数据，偶数列放在低半字节。

越界地址、越界标签或长度错误属于不符合格式的输入。地址或标签在范围内但归属错误，属于可用证书复核的违例。首次有效位置与首次填充位置的违例分别报告。若所有 FP4 系数均为零，来源归属错误仍可导致拒绝。`balancedWordHex` 有值时，证书会证明所有缩放数值变化的组共用该 FP4 模式、该模式和为零，并推导整个矩阵中改变的系数个数。
