# superionic-thermo-verse

硫化物固体電解質の広い組成空間に仮想の相図世界を作り、LLM に組成と合成条件を提案させて室温導電率を最適化する実験場。設計は [DESIGN.md](./DESIGN.md)。

値はすべて合成で、実材料の相図や物性を予測するものではありません。現在使えるのは、固溶体、融液、ガラスを含む相平衡、LLM が実験を回す窓口と比較手法、実験を見る Web 画面です。

## 準備

```bash
uv sync
```

## 相図を調べる

ある組成を 800 K で合成したときの生成相と、急冷後の室温導電率:

```bash
uv run thermo-verse equilibrium Li5.5PS4.5Cl1.5 --temperature 800
```

`--method milling` を付けると、ミリングしたガラスを熱処理した結果になります。平衡では出ない準安定相も作れます:

```bash
uv run thermo-verse equilibrium Li7P3S11 --temperature 540 --method milling
```

元素系に存在する相の一覧（`--stable` で安定相だけ。固溶体は端成分で示します）:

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

比較手法（ランダム、進化的探索、ベイズ最適化）を複数の世界で走らせる:

```bash
uv run thermo-verse bench --worlds 20 --budget 100
```

記録はすべて `runs.sqlite` に残り、`uv run thermo-verse run list` で一覧できます。

LLM と比較手法を、同じ隠れた世界で比べます。[Claude Code](https://code.claude.com/docs) の `claude` コマンドが必要で、LLM の利用量がかかります（既定では 10 世界 × 2 回 × 30 実験）:

```bash
uv run python scripts/evaluate_llm.py --model <モデル名>
```

途中で止めても、同じコマンドで続きから再開します。結果は `evaluation-data/` に入ります。**世界の seed と真値を含むので、公開しないでください**（git には入りません）。これまでの結果は [DESIGN.md](DESIGN.md) の「評価」にあります。

## ブラウザで見る

最初に一度だけ、画面をビルドします。Node.js 26 と pnpm 12 が必要です。

```bash
cd web && pnpm install && pnpm build
```

画面を開きます（`http://127.0.0.1:8000/`）。`serve` と同時に動かせば、LLM の提案、理由、結果が届くたびに表示が更新されます。

```bash
uv run thermo-verse view
```

相図は「三元断面」「温度–組成」「三角柱（3D）」の3通りで見られます。端成分と合成方法は自由に指定できます。計算には数秒かかります。

最初は LLM に見えている情報だけを表示し、「真値も表示」で真の相図を重ねます。この画面は真値を配信するので、評価する LLM にはつながせないでください。

### GitHub Pages で公開する

終わった実験を静的ファイルに書き出してコミットし、Actions の「Deploy to GitHub Pages」を手動で実行します。事前にリポジトリの Settings → Pages で Source を「GitHub Actions」にしてください。

```bash
uv run thermo-verse export RUN --out web/public/api
```

書き出したファイルには seed は入りませんが、**真値が入ります**。公開した世界は、以後の評価には使わないでください。断面は、各実験の組成に合わせて切ったものだけを表示できます。1実験あたり12枚の断面を計算するので、書き出しには1実験で十数秒ほどかかります。

## 開発

```bash
uv run pytest -n auto
```

```bash
uv run ruff check . && uv run ruff format --check .
```

画面（`web/` で実行）。`pnpm dev` は `thermo-verse view` の API に中継します。`pnpm smoke` は実際のブラウザで動かすので、先に `pnpm exec playwright install chromium` が必要です。

```bash
pnpm check && pnpm test && pnpm build && pnpm smoke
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
