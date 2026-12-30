# Frozen `0.1.0` decoder fixtures

The [manifest](manifest.json) pins 21 permanent `0.1.0` archives, their
SHA-256 hashes, decoded lengths and hashes, framing, and required structural
features across every active representation documented in
[`docs/format.md`](../../docs/format.md):

| Inner format | Version (fixture count) | Structural coverage |
| --- | --- | --- |
| `FULG` | `7` (5), `10` (6), `17` (2), `19` (3) | Empty/1B/tiny, bare unchecked, streaming multi-batch, control slots, v10 context groups, SPPE (shared constant & bypass), GPU super-blocks, interleaved direct rANS, WPPE, BCJ, match-length-3, 16-model conditional sequence & adaptive 4/8-class literal entropy, `SUB-rep0` |
| `FBW` | `56` (4) | CPU & CUDA BWT + Joint tiles, genuine GPU-emitted nested `FULG v49`, verbatim, periodic, nested `FULG v7`, filters 76 (LZP) & 77 (member dictionary); `rescue_compat.py` also verifies filters 78–79 (16-bit differential LMS PCM) independently |
| `FGAR` | `1` (1) | Directory tar/PAX archive wrapping checked `FULG v10` |

Eighteen fixtures carry an `FGIC v3` whole-stream checksum; three test bare
unwrapped streams. (`extreme-cpu-v56.fg` and `extreme-cuda-v56.fg`
intentionally confirm byte-identical output between CPU and CUDA `FBW v56`
encoders, giving 21 pinned files across 20 distinct archive payloads.) Keep
existing fixture bytes and hashes frozen from `0.1.0` onward and add new
vectors for future format extensions.

Run the compatibility suite from the source root against a built CLI binary
(pass `--rescue-bin` to reuse a prebuilt `fulgur-rescue`):

```sh
python3 tests/rescue_compat.py PATH_TO_FULGUR c++
```

`tests/rescue_compat.py` checks every fixture's archive hash, decoded byte
stream, structural feature assertions, `--info` metadata, standalone
`rescue/fulgur_rescue.cpp` drift and parity, and generated corruption,
truncation, and retired-version rejection cases.
