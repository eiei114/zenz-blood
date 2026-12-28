# mochi-zenz-blood

かな漢字変換モデル [zenz-v3.5-xsmall](https://huggingface.co/Miwa-Keita/zenz-v3.5-xsmall)（zenz-hc4、Q8_0 GGUF）専用の
CPU 推論エンジン。[Blood](https://github.com/anomalyco/blood) 0.0.23 で書いた共有ライブラリで、C ABI から使う。
同じ ABI の Rust 版が [mochi-zenz-rust](https://github.com/eiei114/mochi-zenz-rust) にあり、速度は Rust 版のほうが上。

- 出力は llama.cpp（[azooKey 版](https://github.com/azooKey/llama.cpp)）と 999 件の読みすべてで一致
- 1 変換 約 6.3 ms（同じ計算機の llama.cpp は 4.8〜7.5 ms、Rust 版は 3.7 ms）

## 性能

i7-1068NG7（4 コア）、短い 5 文の平均。高負荷時は CPU を 8 プロセスで埋めた状態で、値は大きく動く。
メモリは mmap したモデルファイル（58 MB）を除く。

| 構成 | 通常時 | CPU 高負荷時 | メモリ |
|---|---:|---:|---:|
| 2 スレッド（既定） | 6.3 ms | 30 ms | 22 MB |
| 1 スレッド（`./build.sh 1`） | 9.1 ms | 27 ms | 22 MB |

## 使い方

C ABI は [`include/zenz3.h`](include/zenz3.h) の 5 関数。バッファはすべて呼び出し側が確保する。
最小の使用例は [`examples/convert.cpp`](examples/convert.cpp)。

```bash
# モデル (58 MB, CC BY-SA 4.0)
curl -L -o model.gguf \
  https://huggingface.co/Miwa-Keita/zenz-v3.5-xsmall-gguf/resolve/main/ggml-model-Q8_0.gguf

./build.sh    # mise と clang が必要。Blood 0.0.23 は mise が取得する

g++ -O2 -std=c++20 examples/convert.cpp -o convert -ldl
./convert model.gguf ./libmochi_zenz.so キョウトデハタラク
# キョウトデハタラク -> 京都で働く
```

- 入力はカタカナの読み。プロンプトと生成を合わせて 256 トークンまで。
- 貪欲生成のみ。同時に複数のスレッドから呼ぶことは想定していない（未検証）。
- 動作確認は Linux x86-64 だけ。

`build.sh` は既定でビルドした計算機の CPU に合わせる。`BLOOD_CPU=x86-64-v3 ./build.sh` で AVX2、`BLOOD_CPU=generic ./build.sh` で汎用。

## しくみ

- 重みは Q8_0 のまま int8 で持ち、ggml と同じ手順で計算する（活性値の量子化、f16 の KV キャッシュ、足す順序、SiLU の `expf`）
- ワーカーは常駐させず、変換のたびに 1 本起こして終わったら閉じる。起こせなければ 1 スレッドで動く。
  3〜4 スレッドにすると通常時は速くなるが、CPU が混んだときに遅くなるため既定は 2 スレッド
- 行列演算は境界検査を省くため生ポインタで書き、`src/raw.blood` にまとめた入口からだけ呼ぶ
- engram 表（約 32 MB）は写さず、mmap したモデルファイルから直接読む
- `src/consts.blood` は `scripts/gen_consts.py` が `model.gguf` から、`src/kernels.blood` は `scripts/gen_kernels.py` が生成する

## 検証

```bash
g++ -O2 -std=c++20 -Wno-narrowing tests/zenz_check.cpp -o tests/zenz-check -ldl
L=./libmochi_zenz.so
./tests/zenz-check check model.gguf bench/golden.tsv $L   # llama.cpp の出力 999 件との一致と境界値
./tests/zenz-check bench model.gguf 60 $L                 # 速度。複数の .so を並べると交互に測る
./tests/zenz-check load  model.gguf 8 $L                  # CPU を 8 プロセスで埋めた状態での速度
./tests/zenz-check fuzz  model.gguf 1 REF.so $L           # 乱数入力で別の実装 (REF.so) と全出力を比べる

g++ -O2 -std=c++20 -Wno-narrowing tests/corrupt_test.cpp -o tests/corrupt-test -ldl
prlimit --core=1 tests/corrupt-test model.gguf $L         # 壊れたモデルファイル
g++ -O2 -std=c++20 -Wno-narrowing tests/lifecycle_test.cpp -o tests/lifecycle-test -ldl
prlimit --core=1 tests/lifecycle-test model.gguf $L       # dlclose、fork、待機中の CPU
```

## ライセンス

コードは [MIT](LICENSE)。`bench/golden.tsv` は CC BY-SA 4.0。モデルは含まない。詳細は [THIRD_PARTY.md](THIRD_PARTY.md)。
