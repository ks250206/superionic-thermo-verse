import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { useLayers, type SectionQuery } from "../lib/api";
import { logSigma, methodName, scaleStep, seriesText, subscript } from "../lib/format";
import { area, parts } from "../lib/geometry";
import type { Experiment, Meta, Pair, SectionDocument } from "../lib/types";
import { Notice, ScaleLegend } from "./ui";

interface Props {
  runId: string;
  meta: Meta;
  query: SectionQuery;
  placed: SectionDocument["experiments"];
  truth: boolean;
  experiments: Experiment[];
  selected: Experiment | null;
  onSelect: (experiment: number) => void;
}

const HEIGHT = 1.25; // of the prism, in units of the triangle's side
const ROOT = Math.sqrt(3) / 2;

/**
 * A solid solution is a line in this plane, without width. Where a grid point
 * happens to hit it, the section holds a narrow field that has no meaning.
 */
function isSliver(outline: readonly Pair[][]): boolean {
  let length = 0;
  for (const loop of outline)
    loop.forEach((p, i) => {
      const q = loop[(i + 1) % loop.length]!;
      length += Math.hypot(p[0] - q[0], p[1] - q[1]);
    });
  return Math.abs(outline.reduce((sum, l) => sum + area(l), 0)) < 0.015 * length;
}

/** Fractions of the second and third member to the floor plan, centred. */
const plan = ([b, c]: Pair): [number, number] => [b + c / 2 - 0.5, c * ROOT - ROOT / 3];

/** Composition triangle with temperature upwards: a stack of ternary sections. */
export default function Prism(props: Props) {
  const { runId, meta, query, placed, truth, experiments, selected, onSelect } = props;
  const temperatures = meta.prism_temperatures;
  const { layers, error } = useLayers(runId, meta.live, truth ? query : null, temperatures);
  const series = useMemo(
    () => [...new Set(layers.flatMap((l) => l.regions.flatMap((r) => r.phases)))].toSorted(),
    [layers],
  );
  const main = selected?.truth?.phases[0];
  const [picked, setPicked] = useState<string | null>(null);
  const wanted = picked ?? main?.series ?? main?.id ?? null;
  const shown = wanted !== null && series.includes(wanted) ? wanted : (series[0] ?? null);
  const box = useRef<HTMLDivElement | null>(null);
  const [supported] = useState(() => !!document.createElement("canvas").getContext("webgl2"));
  const scene = useRef<Stage | null>(null);

  useEffect(() => {
    if (!box.current) return;
    const stage = new Stage(box.current);
    scene.current = stage;
    return () => {
      scene.current = null;
      stage.dispose();
    };
  }, []);

  const number = selected?.experiment ?? null;
  useEffect(() => {
    scene.current?.draw({
      members: query.members,
      temperatures,
      layers: truth ? layers : [],
      series: shown,
      number,
      onSelect,
      samples: placed.flatMap((p) => {
        const e = experiments.find((x) => x.experiment === p.experiment);
        return e ? [{ e, at: [p.at[1]!, p.at[2]!] as Pair }] : [];
      }),
    });
  }, [query, temperatures, layers, truth, shown, number, onSelect, placed, experiments]);

  if (!supported) return <Notice>このブラウザでは 3D 表示（WebGL）を使えません。</Notice>;
  return (
    <div>
      {truth && (
        <div className="mb-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted">
          <label className="flex items-center gap-2">
            色を付ける相
            <select
              className="field text-sm text-fg"
              value={shown ?? ""}
              onChange={(e) => setPicked(e.target.value)}
            >
              {series.map((s) => (
                <option key={s} value={s}>
                  {seriesText(s)}
                </option>
              ))}
            </select>
          </label>
          <span aria-live="polite">
            {error
              ? `一部の温度を計算できません: ${error}`
              : layers.length < temperatures.length
                ? `計算中 ${layers.length} / ${temperatures.length} 温度`
                : `${temperatures[0]}–${temperatures.at(-1)} K の ${layers.length} 温度、${methodName(query.method)}`}
          </span>
        </div>
      )}
      <div
        ref={box}
        role="img"
        aria-label={`${query.members.join("–")} の三角柱、縦軸は温度`}
        data-layers={truth ? layers.length : 0}
        className="relative h-[520px] w-full touch-none overflow-hidden"
      />
      <div className="mt-2 flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-muted">
        {truth && (
          <>
            <span>小さな点は選んだ相が取る組成（色は log σ）</span>
            <Key opacity={0.25}>その相が共存する範囲</Key>
            {shown === "liquid" && <Key opacity={0.75}>液相だけの範囲</Key>}
          </>
        )}
        <span>橙の縁の球は実験</span>
        <ScaleLegend />
      </div>
      <p className="mt-1 text-xs text-muted">
        ドラッグで回転、ホイールで拡大します。球をクリックすると実験を選びます。
      </p>
    </div>
  );
}

function Key({ opacity, children }: { opacity: number; children: string }) {
  return (
    <span className="flex items-center gap-1.5">
      <span
        aria-hidden
        className="size-3 rounded-xs"
        style={{ background: "var(--series-1)", opacity }}
      />
      {children}
    </span>
  );
}

interface Content {
  members: string[];
  temperatures: number[];
  layers: SectionDocument[];
  series: string | null;
  number: number | null;
  onSelect: (experiment: number) => void;
  samples: { e: Experiment; at: Pair }[];
}

/** The Three.js side: owns the canvas and redraws only when something changes. */
class Stage {
  private readonly renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(32, 1, 0.1, 50);
  private readonly controls: OrbitControls;
  private readonly observer: ResizeObserver;
  private readonly dark = matchMedia("(prefers-color-scheme: dark)");
  private content: Content | null = null;
  private labels: { element: HTMLSpanElement; at: THREE.Vector3 }[] = [];
  private frame = 0;
  private down: Pair = [0, 0];

  private readonly box: HTMLElement;

  constructor(box: HTMLElement) {
    this.box = box;
    const canvas = this.renderer.domElement;
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    box.append(canvas);
    this.camera.position.set(1.5, 1.35, 3.4);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enablePan = false;
    this.controls.minDistance = 2;
    this.controls.maxDistance = 7;
    this.controls.addEventListener("change", this.render);
    canvas.addEventListener("pointerdown", (e) => (this.down = [e.clientX, e.clientY]));
    canvas.addEventListener("pointerup", this.pick);
    this.dark.addEventListener("change", this.redraw);
    this.observer = new ResizeObserver(() => {
      const { clientWidth: w, clientHeight: h } = box;
      if (!w || !h) return;
      this.renderer.setSize(w, h);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.render();
    });
    this.observer.observe(box);
  }

  dispose() {
    cancelAnimationFrame(this.frame);
    this.observer.disconnect();
    this.dark.removeEventListener("change", this.redraw);
    this.controls.dispose();
    this.clear();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }

  draw(content: Content) {
    this.content = content;
    this.redraw();
  }

  private readonly render = () => {
    cancelAnimationFrame(this.frame);
    this.frame = requestAnimationFrame(() => {
      this.renderer.render(this.scene, this.camera);
      const { clientWidth: w, clientHeight: h } = this.box;
      for (const { element, at } of this.labels) {
        const p = at.clone().project(this.camera);
        const [x, y] = [((p.x + 1) / 2) * w, ((1 - p.y) / 2) * h];
        element.style.transform = `translate(${x}px, ${y}px) translate(-50%, -50%)`;
      }
    });
  };

  private clear() {
    this.scene.traverse((o) => {
      if (o instanceof THREE.Mesh || o instanceof THREE.LineSegments) {
        (o.geometry as THREE.BufferGeometry).dispose();
        (o.material as THREE.Material).dispose();
      }
    });
    this.scene.clear();
    for (const l of this.labels) l.element.remove();
    this.labels = [];
  }

  private readonly redraw = () => {
    this.clear();
    if (!this.content) return;
    const { members, temperatures, layers, series, samples, number } = this.content;
    const style = getComputedStyle(document.documentElement);
    const color = (name: string) => new THREE.Color(style.getPropertyValue(name).trim());
    const [lo, hi] = [temperatures[0]!, temperatures.at(-1)!];
    const up = (t: number) => ((t - lo) / (hi - lo) - 0.5) * HEIGHT;
    const at = (p: Pair, t: number) => {
      const [x, z] = plan(p);
      return new THREE.Vector3(x, up(t), -z);
    };
    const lines = (points: THREE.Vector3[], name: string, opacity = 1) =>
      this.scene.add(
        new THREE.LineSegments(
          new THREE.BufferGeometry().setFromPoints(points),
          new THREE.LineBasicMaterial({ color: color(name), transparent: opacity < 1, opacity }),
        ),
      );

    const corners: Pair[] = [
      [0, 0],
      [1, 0],
      [0, 1],
    ];
    const edges: THREE.Vector3[] = [];
    corners.forEach((c, i) => {
      const next = corners[(i + 1) % 3]!;
      edges.push(at(c, lo), at(next, lo), at(c, hi), at(next, hi), at(c, lo), at(c, hi));
      const [x, z] = plan(c);
      const out = new THREE.Vector3(x * 1.2, up(lo) - 0.05, -z * 1.2);
      this.label(subscript(members[i]!), out, "font-semibold text-fg");
    });
    lines(edges, "--fg");
    for (const t of temperatures.filter((v) => v % 300 === 0 || v === lo || v === hi)) {
      const [x, z] = plan([0, 0]);
      this.label(`${t} K`, new THREE.Vector3(x - 0.16, up(t), -z), "num text-muted");
    }

    const half = temperatures.length > 1 ? HEIGHT / (temperatures.length - 1) / 2 : 0;
    for (const layer of layers) {
      const y = up(layer.temperatures[0]);
      const borders: THREE.Vector3[] = [];
      for (const r of layer.regions) {
        for (const loop of r.outline)
          loop.forEach((p, i) => {
            const t = layer.temperatures[0];
            borders.push(at(p, t), at(loop[(i + 1) % loop.length]!, t));
          });
        if (series === null || !r.phases.includes(series)) continue;
        // Single-phase fields get a thickness, so that their stack reads as a body.
        const alone = r.phases.length === 1;
        if (alone && isSliver(r.outline)) continue;
        const bottom = Math.max(y - half, -HEIGHT / 2);
        const depth = alone ? Math.min(y + half, HEIGHT / 2) - bottom : 0;
        for (const part of parts(r.outline)) {
          const shape = new THREE.Shape(part.outer.map((p) => new THREE.Vector2(...plan(p))));
          for (const hole of part.holes)
            shape.holes.push(new THREE.Path(hole.map((p) => new THREE.Vector2(...plan(p)))));
          const geometry = depth
            ? new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false })
            : new THREE.ShapeGeometry(shape);
          const mesh = new THREE.Mesh(
            geometry,
            new THREE.MeshBasicMaterial({
              color: color("--series-1"),
              transparent: true,
              opacity: alone ? 0.45 : 0.16,
              side: THREE.DoubleSide,
              depthWrite: false,
            }),
          );
          mesh.rotation.x = -Math.PI / 2;
          mesh.position.y = alone ? bottom : y;
          this.scene.add(mesh);
        }
      }
      lines(borders, "--muted", 0.35);
      this.compositions(layer, series, (p) => at(p, layer.temperatures[0]), color);
    }

    for (const { e, at: p } of samples) {
      const on = e.experiment === number;
      const ball = new THREE.Mesh(
        new THREE.SphereGeometry(0.024, 20, 14),
        new THREE.MeshBasicMaterial({ color: color(`--seq-${scaleStep(e.observed.log_sigma)}`) }),
      );
      ball.position.copy(at(p, e.temperature ?? lo));
      ball.userData.experiment = e.experiment;
      const rim = new THREE.Mesh(
        new THREE.SphereGeometry(on ? 0.04 : 0.029, 20, 14),
        new THREE.MeshBasicMaterial({ color: color("--series-2"), side: THREE.BackSide }),
      );
      rim.position.copy(ball.position);
      rim.userData.experiment = e.experiment;
      this.scene.add(ball, rim);
      if (on) {
        const text = `${e.experiment}: ${logSigma(e.observed.log_sigma)}`;
        const above = ball.position.clone().add(new THREE.Vector3(0, 0.09, 0));
        this.label(text, above, "num rounded-sm bg-bg px-1 text-fg");
      }
    }
    this.render();
  };

  /** Compositions that the phase itself takes, joined where they are neighbours. */
  private compositions(
    layer: SectionDocument,
    series: string | null,
    at: (p: Pair) => THREE.Vector3,
    color: (name: string) => THREE.Color,
  ) {
    const found = layer.compounds
      .filter((c) => c.series === series)
      .map((c) => ({ at: at([c.at[1]!, c.at[2]!]), step: scaleStep(c.log_sigma) }));
    if (series === "liquid") return; // fills an area, which is drawn already
    const joined: THREE.Vector3[] = [];
    for (const c of found) {
      const ball = new THREE.Mesh(
        new THREE.SphereGeometry(0.011, 10, 8),
        new THREE.MeshBasicMaterial({ color: color(`--seq-${c.step}`) }),
      );
      ball.position.copy(c.at);
      this.scene.add(ball);
      for (const other of found)
        if (other !== c && other.at.distanceTo(c.at) < 0.06) joined.push(c.at, other.at);
    }
    this.scene.add(
      new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints(joined),
        new THREE.LineBasicMaterial({ color: color("--series-1") }),
      ),
    );
  }

  private label(text: string, at: THREE.Vector3, style: string) {
    const element = document.createElement("span");
    element.textContent = text;
    element.className = `pointer-events-none absolute top-0 left-0 text-xs whitespace-nowrap ${style}`;
    this.box.append(element);
    this.labels.push({ element, at });
  }

  private readonly pick = (event: PointerEvent) => {
    if (Math.hypot(event.clientX - this.down[0], event.clientY - this.down[1]) > 4) return;
    const r = this.renderer.domElement.getBoundingClientRect();
    const mouse = new THREE.Vector2(
      ((event.clientX - r.left) / r.width) * 2 - 1,
      1 - ((event.clientY - r.top) / r.height) * 2,
    );
    const ray = new THREE.Raycaster();
    ray.setFromCamera(mouse, this.camera);
    const hit = ray
      .intersectObjects(this.scene.children)
      .find((h) => h.object.userData.experiment !== undefined);
    if (hit) this.content?.onSelect(hit.object.userData.experiment as number);
  };
}
