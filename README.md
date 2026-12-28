# superionic-thermo-verse

硫化物固体電解質の広い組成空間に仮想の相図世界を作り、LLM に組成と合成条件を提案させて室温導電率を最適化する実験場。設計は [DESIGN.md](./DESIGN.md)。

値はすべて合成で、実材料の相図や物性を予測するものではありません。現在使えるのは相の生成と相平衡（M1）です。LLM の窓口と画面はまだありません。

## 使い方

```bash
uv sync
```

ある組成を 800 K で合成したときの生成相と、急冷後の室温導電率:

```bash
uv run thermo-verse equilibrium Li5.5PS4.5Cl1.5 --temperature 800
```

元素系に存在する相の一覧（`--stable` で安定相だけ）:

```bash
uv run thermo-verse phases Li-P-S --stable --temperature 800
```

元素と価数の表:

```bash
uv run thermo-verse elements
```

`--world counterfactual --seed 7` を付けると、どの物質が良いかが現実と違う架空の世界になります。CLI は真値を表示するので、LLM の評価では LLM に使わせないでください。

## 開発

```bash
uv run pytest
```

```bash
uv run ruff check . && uv run ruff format --check .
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
