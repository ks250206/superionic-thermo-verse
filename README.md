# superionic-thermo-verse

硫化物固体電解質の広い組成空間に仮想の相図世界を作り、LLM に組成と合成条件を提案させて室温導電率を最適化する実験場。設計は [DESIGN.md](./DESIGN.md)。

値はすべて合成で、実材料の相図や物性を予測するものではありません。現在は設計段階で、機能は未実装です。

```bash
uv sync
```

## prototype/

設計書にある「試作で確認済み」の数値を出した使い捨てコード。本実装には使いません。

```bash
uv run python prototype/run.py
```

相平衡の計算時間と整合性、既知組成での生成相を表示します。

```bash
uv run python prototype/lab.py
```

組成と合成温度を渡す窓口の例と、ランダム探索と進化的探索の比較（20世界、各200実験）を表示します。
