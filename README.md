# superionic-thermo-verse

硫化物固体電解質の広い組成空間に仮想の相図世界を作り、LLM に組成と合成条件を提案させて室温導電率を最適化する実験場。設計は [DESIGN.md](./DESIGN.md)。

値はすべて合成で、実材料の相図や物性を予測するものではありません。現在使えるのは、相の生成と相平衡（M1）、LLM が実験を回す窓口と比較手法（M2）です。Web 画面はまだありません。

## 準備

```bash
uv sync
```

## 相図を調べる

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

## LLM に実験させる

1. 実験の枠を作ります。表示される ID を以下の `RUN` に使います。seed を省くと、乱数で決まり表示されません。

   ```bash
   uv run thermo-verse run new --world counterfactual --budget 50 --agent "モデル名"
   ```

2. MCP の窓口を立ち上げます（`http://127.0.0.1:8765/mcp`）。

   ```bash
   uv run thermo-verse serve RUN
   ```

3. LLM をつなぎます。HTTP の MCP に対応していれば何でも使えます。Claude Code の例（このリポジトリの**外**のフォルダで実行）:

   ```bash
   claude -p "Use the lab tools to find the best room-temperature Li-ion conductor. Start with describe_lab, learn from each result, and use the whole budget. Then report your best result." --tools "" --strict-mcp-config --mcp-config '{"mcpServers":{"lab":{"type":"http","url":"http://127.0.0.1:8765/mcp"}}}' --allowedTools "mcp__lab__*" < /dev/null
   ```

   `--tools ""` は必ず付けてください。ファイルやシェルを使えると、`runs.sqlite` やコードから答えを読めてしまいます。

4. 結果を真値付きで見ます。

   ```bash
   uv run thermo-verse run show RUN --reasons
   ```

比較手法（ランダム、進化的探索）を複数の世界で走らせる:

```bash
uv run thermo-verse bench --worlds 20 --budget 100
```

記録はすべて `runs.sqlite` に残り、`uv run thermo-verse run list` で一覧できます。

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
