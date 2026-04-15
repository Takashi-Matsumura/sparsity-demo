"use client";

import { useMemo, useState } from "react";
import {
  generateDataset,
  lambdaMax,
  lassoCoordinateDescent,
  residualRmse,
} from "./lib/lasso";

const N = 100;
const P = 20;
const ACTIVE_INDICES = [2, 5, 9, 13, 17];
const ACTIVE_COEFS = [2.5, -1.8, 3.0, 1.5, -2.2];
const NOISE = 0.8;

export default function Home() {
  const [seed, setSeed] = useState(42);
  const [lambdaRatio, setLambdaRatio] = useState(0.1);

  const data = useMemo(
    () =>
      generateDataset(N, P, ACTIVE_INDICES, ACTIVE_COEFS, NOISE, seed),
    [seed],
  );

  const lMax = useMemo(() => lambdaMax(data), [data]);
  const lambda = lambdaRatio * lMax;

  const beta = useMemo(
    () => lassoCoordinateDescent(data, lambda),
    [data, lambda],
  );

  const rmse = useMemo(() => residualRmse(data, beta), [data, beta]);

  const activeSet = new Set(ACTIVE_INDICES);
  const nonZeroIdx = beta
    .map((b, i) => ({ b, i }))
    .filter(({ b }) => Math.abs(b) > 1e-6);
  const truePositive = nonZeroIdx.filter(({ i }) => activeSet.has(i)).length;
  const falsePositive = nonZeroIdx.filter(({ i }) => !activeSet.has(i)).length;
  const falseNegative = ACTIVE_INDICES.length - truePositive;

  const maxAbsCoef = Math.max(
    ...ACTIVE_COEFS.map(Math.abs),
    ...beta.map(Math.abs),
    1,
  );

  const chartW = 720;
  const chartH = 280;
  const padding = { top: 20, right: 20, bottom: 40, left: 40 };
  const plotW = chartW - padding.left - padding.right;
  const plotH = chartH - padding.top - padding.bottom;
  const barGroupW = plotW / P;
  const barW = barGroupW * 0.7;
  const yScale = (v: number) =>
    Math.round(((v / maxAbsCoef) * (plotH / 2)) * 100) / 100;
  const zeroY = padding.top + plotH / 2;

  return (
    <div className="flex flex-col flex-1 items-center bg-zinc-50 dark:bg-zinc-950 min-h-screen">
      <main className="w-full max-w-4xl px-6 py-12 flex flex-col gap-8">
        <header className="flex flex-col gap-3">
          <h1 className="text-3xl font-semibold tracking-tight">
            Sparsity Demo — LASSO 回帰
          </h1>
          <p className="text-sm leading-6 text-zinc-600 dark:text-zinc-400">
            {P} 個の特徴量のうち、本当に目的変数に効いているのは{" "}
            <span className="font-semibold">{ACTIVE_INDICES.length} 個だけ</span>
            です。LASSO は正則化強度{" "}
            <code className="text-pink-600 dark:text-pink-400">λ</code>{" "}
            を大きくするほど、係数を強制的に 0 に押し込みます。スライダーを動かして、不要な特徴量が
            0 になっていく様子を観察してください。
          </p>
        </header>

        <section className="flex flex-col gap-4 bg-white dark:bg-zinc-900 rounded-lg border border-zinc-200 dark:border-zinc-800 p-5">
          <div className="flex flex-col gap-2">
            <div className="flex items-center justify-between">
              <label className="text-sm font-medium">
                正則化強度 λ (λ_max に対する比率)
              </label>
              <span className="font-mono text-sm tabular-nums">
                {lambdaRatio.toFixed(3)} × λ_max ={" "}
                <span className="text-pink-600 dark:text-pink-400">
                  {lambda.toFixed(4)}
                </span>
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.005}
              value={lambdaRatio}
              onChange={(e) => setLambdaRatio(parseFloat(e.target.value))}
              className="w-full accent-pink-600"
            />
            <div className="flex justify-between text-xs text-zinc-500">
              <span>0 (通常の最小二乗)</span>
              <span>1 (全係数が 0)</span>
            </div>
          </div>
          <div className="flex gap-3">
            <button
              onClick={() => setSeed(Math.floor(Math.random() * 100000))}
              className="px-4 py-2 text-sm rounded-md bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-900 hover:opacity-90 transition"
            >
              データを再生成
            </button>
            <button
              onClick={() => setLambdaRatio(0)}
              className="px-4 py-2 text-sm rounded-md border border-zinc-300 dark:border-zinc-700 hover:bg-zinc-100 dark:hover:bg-zinc-800 transition"
            >
              λ = 0
            </button>
            <button
              onClick={() => setLambdaRatio(0.1)}
              className="px-4 py-2 text-sm rounded-md border border-zinc-300 dark:border-zinc-700 hover:bg-zinc-100 dark:hover:bg-zinc-800 transition"
            >
              λ = 0.1
            </button>
            <button
              onClick={() => setLambdaRatio(0.5)}
              className="px-4 py-2 text-sm rounded-md border border-zinc-300 dark:border-zinc-700 hover:bg-zinc-100 dark:hover:bg-zinc-800 transition"
            >
              λ = 0.5
            </button>
          </div>
        </section>

        <section className="bg-white dark:bg-zinc-900 rounded-lg border border-zinc-200 dark:border-zinc-800 p-5">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-lg font-medium">推定された係数 β</h2>
            <div className="flex gap-4 text-xs">
              <LegendBox color="bg-emerald-500" label="正しく選ばれた変数" />
              <LegendBox color="bg-rose-500" label="誤って選ばれた変数" />
              <LegendBox
                color="border-2 border-zinc-500 border-dashed bg-transparent"
                label="真の係数"
              />
            </div>
          </div>
          <svg
            viewBox={`0 0 ${chartW} ${chartH}`}
            className="w-full h-auto"
          >
            <line
              x1={padding.left}
              y1={zeroY}
              x2={chartW - padding.right}
              y2={zeroY}
              stroke="currentColor"
              strokeWidth={1}
              className="text-zinc-400 dark:text-zinc-600"
            />
            {[-maxAbsCoef, maxAbsCoef].map((v) => (
              <text
                key={v}
                x={padding.left - 6}
                y={zeroY - yScale(v) + 4}
                textAnchor="end"
                fontSize={10}
                className="fill-zinc-500"
              >
                {v.toFixed(1)}
              </text>
            ))}
            <text
              x={padding.left - 6}
              y={zeroY + 4}
              textAnchor="end"
              fontSize={10}
              className="fill-zinc-500"
            >
              0
            </text>

            {Array.from({ length: P }).map((_, i) => {
              const x = padding.left + i * barGroupW + (barGroupW - barW) / 2;
              const bVal = beta[i];
              const tVal = data.trueBeta[i];
              const isActive = activeSet.has(i);
              const isSelected = Math.abs(bVal) > 1e-6;

              const barH = Math.abs(yScale(bVal));
              const barY = bVal >= 0 ? zeroY - barH : zeroY;

              let fill = "fill-zinc-300 dark:fill-zinc-700";
              if (isSelected && isActive) fill = "fill-emerald-500";
              else if (isSelected && !isActive) fill = "fill-rose-500";

              const trueH = Math.abs(yScale(tVal));
              const trueY = tVal >= 0 ? zeroY - trueH : zeroY;

              return (
                <g key={i}>
                  {isSelected && (
                    <rect
                      x={x}
                      y={barY}
                      width={barW}
                      height={barH}
                      className={fill}
                      rx={2}
                    />
                  )}
                  {tVal !== 0 && (
                    <rect
                      x={x - 1}
                      y={trueY}
                      width={barW + 2}
                      height={trueH}
                      fill="none"
                      stroke="currentColor"
                      strokeWidth={1.2}
                      strokeDasharray="3 2"
                      className="text-zinc-700 dark:text-zinc-300"
                    />
                  )}
                  <text
                    x={x + barW / 2}
                    y={chartH - padding.bottom + 14}
                    textAnchor="middle"
                    fontSize={9}
                    className="fill-zinc-500"
                  >
                    {i}
                  </text>
                </g>
              );
            })}
            <text
              x={chartW / 2}
              y={chartH - 6}
              textAnchor="middle"
              fontSize={11}
              className="fill-zinc-500"
            >
              特徴量のインデックス
            </text>
          </svg>
        </section>

        <section className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <StatCard
            label="選択された変数"
            value={`${nonZeroIdx.length} / ${P}`}
            hint="β ≠ 0 の個数"
          />
          <StatCard
            label="正しく選択"
            value={`${truePositive} / ${ACTIVE_INDICES.length}`}
            hint="true positive"
            tone="ok"
          />
          <StatCard
            label="誤って選択"
            value={`${falsePositive}`}
            hint="false positive"
            tone={falsePositive > 0 ? "warn" : "ok"}
          />
          <StatCard
            label="学習 RMSE"
            value={rmse.toFixed(3)}
            hint="小さいほど当てはまり良"
          />
        </section>

        <section className="bg-white dark:bg-zinc-900 rounded-lg border border-zinc-200 dark:border-zinc-800 p-5 text-sm leading-6">
          <h2 className="text-base font-medium mb-2">読み取りポイント</h2>
          <ul className="list-disc pl-5 space-y-1 text-zinc-700 dark:text-zinc-300">
            <li>
              <b>λ = 0</b>: 通常の最小二乗。ノイズに引きずられ、無関係な特徴量にも小さな係数が付く。
            </li>
            <li>
              <b>λ を上げる</b>: 無関係な特徴量（赤）が次々と 0 に落ちる。これが{" "}
              <b>スパース性</b> の効果。
            </li>
            <li>
              <b>適切な λ</b>: 正しい 5 個（緑）だけが残り、破線（真の係数）とほぼ一致する。
            </li>
            <li>
              <b>λ を上げすぎる</b>: 本当に効いている変数まで 0 になり、RMSE が急上昇する。
            </li>
            <li>
              「データを再生成」で別のシード・別のノイズ実現でも同じ傾向が再現されることを確認できる。
            </li>
          </ul>
        </section>

        <footer className="text-xs text-zinc-500 pb-4">
          n = {N} サンプル, p = {P} 特徴量, 真の非ゼロ = {ACTIVE_INDICES.length} 個,
          ノイズ σ = {NOISE}, λ_max = {lMax.toFixed(4)}
        </footer>
      </main>
    </div>
  );
}

function LegendBox({ color, label }: { color: string; label: string }) {
  return (
    <div className="flex items-center gap-1.5">
      <span className={`inline-block w-3 h-3 rounded-sm ${color}`} />
      <span className="text-zinc-600 dark:text-zinc-400">{label}</span>
    </div>
  );
}

function StatCard({
  label,
  value,
  hint,
  tone = "neutral",
}: {
  label: string;
  value: string;
  hint: string;
  tone?: "neutral" | "ok" | "warn";
}) {
  const toneClass =
    tone === "ok"
      ? "text-emerald-600 dark:text-emerald-400"
      : tone === "warn"
        ? "text-rose-600 dark:text-rose-400"
        : "text-zinc-900 dark:text-zinc-100";
  return (
    <div className="bg-white dark:bg-zinc-900 rounded-lg border border-zinc-200 dark:border-zinc-800 p-4">
      <div className="text-xs text-zinc-500">{label}</div>
      <div className={`text-2xl font-semibold tabular-nums ${toneClass}`}>
        {value}
      </div>
      <div className="text-xs text-zinc-400 mt-1">{hint}</div>
    </div>
  );
}
