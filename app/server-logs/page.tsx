"use client";

import { useMemo, useState } from "react";
import { generateLogDataset } from "../lib/server-logs";
import {
  lambdaMax,
  lassoCoordinateDescent,
  residualRmse,
  type Dataset,
} from "../lib/lasso";

const N = 500;

export default function ServerLogsPage() {
  const [seed, setSeed] = useState(7);
  const [lambdaRatio, setLambdaRatio] = useState(0.08);

  const log = useMemo(() => generateLogDataset(N, seed), [seed]);
  const dataset: Dataset = useMemo(
    () => ({
      X: log.X,
      y: log.y,
      trueBeta: log.trueBetaStd,
      n: log.n,
      p: log.p,
    }),
    [log],
  );

  const lMax = useMemo(() => lambdaMax(dataset), [dataset]);
  const lambda = lambdaRatio * lMax;
  const beta = useMemo(
    () => lassoCoordinateDescent(dataset, lambda),
    [dataset, lambda],
  );
  const rmse = useMemo(() => residualRmse(dataset, beta), [dataset, beta]);

  const trueNonZero = log.trueBetaStd
    .map((b, i) => ({ b, i }))
    .filter((r) => Math.abs(r.b) > 1e-6);
  const trueSet = new Set(trueNonZero.map((r) => r.i));

  const discovered = beta
    .map((b, i) => ({ b, i, label: log.featureLabels[i] }))
    .filter((r) => Math.abs(r.b) > 1e-6)
    .sort((a, b) => Math.abs(b.b) - Math.abs(a.b));

  const truePositives = discovered.filter((r) => trueSet.has(r.i)).length;
  const falsePositives = discovered.filter((r) => !trueSet.has(r.i)).length;

  const maxAbsCoef = Math.max(
    ...log.trueBetaStd.map(Math.abs),
    ...beta.map(Math.abs),
    1,
  );

  const chartW = 760;
  const rowH = 28;
  const chartH = log.p * rowH + 40;
  const labelW = 200;
  const barAreaX = labelW;
  const barAreaW = chartW - labelW - 30;
  const centerX = barAreaX + barAreaW / 2;
  const xScale = (v: number) =>
    Math.round(((v / maxAbsCoef) * (barAreaW / 2)) * 100) / 100;

  return (
    <div className="flex flex-col flex-1 bg-zinc-50 dark:bg-zinc-950 min-h-screen">
      <main className="w-full max-w-5xl mx-auto px-6 py-10 flex flex-col gap-8">
        <header className="flex flex-col gap-3">
          <h1 className="text-3xl font-semibold tracking-tight">
            サーバログ解析 — レイテンシー支配要因の発見
          </h1>
          <p className="text-sm leading-6 text-zinc-600 dark:text-zinc-400">
            AI 推論サーバから取得した {N} 件の疑似リクエストログから、応答時間
            (duration_ms) を支配している要因を LASSO が自動発見します。{log.p}{" "}
            個の候補メトリクスのうち、本当に効いているのはごく少数です。λ を調整してスパース解の挙動を観察してください。
          </p>
        </header>

        <section className="bg-white dark:bg-zinc-900 rounded-lg border border-zinc-200 dark:border-zinc-800 p-5">
          <h2 className="text-base font-medium mb-3">ログサンプル (先頭 5 件)</h2>
          <div className="overflow-x-auto">
            <table className="text-xs tabular-nums w-full">
              <thead>
                <tr className="text-zinc-500 border-b border-zinc-200 dark:border-zinc-800">
                  <th className="text-left py-1 pr-3">#</th>
                  <th className="text-right py-1 pr-3">gpu%</th>
                  <th className="text-right py-1 pr-3">slot稼働率</th>
                  <th className="text-right py-1 pr-3">入力tok</th>
                  <th className="text-right py-1 pr-3">出力tok</th>
                  <th className="text-right py-1 pr-3">cpu%</th>
                  <th className="text-right py-1 pr-3">mem%</th>
                  <th className="text-right py-1 pr-3 text-pink-600 dark:text-pink-400">
                    duration_ms
                  </th>
                </tr>
              </thead>
              <tbody>
                {log.records.slice(0, 5).map((r, i) => (
                  <tr
                    key={i}
                    className="border-b border-zinc-100 dark:border-zinc-800"
                  >
                    <td className="py-1 pr-3">{i}</td>
                    <td className="text-right py-1 pr-3">
                      {r.gpu_pct.toFixed(1)}
                    </td>
                    <td className="text-right py-1 pr-3">
                      {r.slots_active_ratio.toFixed(2)}
                    </td>
                    <td className="text-right py-1 pr-3">{r.prompt_tokens}</td>
                    <td className="text-right py-1 pr-3">
                      {r.completion_tokens}
                    </td>
                    <td className="text-right py-1 pr-3">
                      {r.cpu_pct.toFixed(1)}
                    </td>
                    <td className="text-right py-1 pr-3">
                      {r.memory_pct.toFixed(1)}
                    </td>
                    <td className="text-right py-1 pr-3 font-semibold text-pink-600 dark:text-pink-400">
                      {r.duration_ms.toFixed(0)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-zinc-500 mt-2">
            ※ これは疑似ログです。別プロジェクト{" "}
            <a
              href="https://github.com/Takashi-Matsumura/aimonitor-demo"
              target="_blank"
              rel="noopener noreferrer"
              className="underline hover:text-zinc-700 dark:hover:text-zinc-300"
            >
              aimonitor-demo
            </a>{" "}
            が収集するメトリクス体系に対応しています。
          </p>
        </section>

        <section className="flex flex-col gap-4 bg-white dark:bg-zinc-900 rounded-lg border border-zinc-200 dark:border-zinc-800 p-5">
          <div className="flex flex-col gap-2">
            <div className="flex items-center justify-between">
              <label className="text-sm font-medium">
                正則化強度 λ (λ_max 比)
              </label>
              <span className="font-mono text-sm tabular-nums">
                {lambdaRatio.toFixed(3)} × λ_max ={" "}
                <span className="text-pink-600 dark:text-pink-400">
                  {lambda.toFixed(2)}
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
          <div className="flex flex-wrap gap-3">
            <button
              onClick={() => setSeed(Math.floor(Math.random() * 100000))}
              className="px-4 py-2 text-sm rounded-md bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-900 hover:opacity-90 transition"
            >
              別の日のログを生成
            </button>
            {[0, 0.05, 0.1, 0.25, 0.5].map((r) => (
              <button
                key={r}
                onClick={() => setLambdaRatio(r)}
                className="px-3 py-2 text-sm rounded-md border border-zinc-300 dark:border-zinc-700 hover:bg-zinc-100 dark:hover:bg-zinc-800"
              >
                λ = {r}
              </button>
            ))}
          </div>
        </section>

        <section className="bg-white dark:bg-zinc-900 rounded-lg border border-zinc-200 dark:border-zinc-800 p-5">
          <div className="flex items-center justify-between mb-3 flex-wrap gap-2">
            <h2 className="text-lg font-medium">LASSO 推定係数 (標準化空間)</h2>
            <div className="flex gap-3 text-xs flex-wrap">
              <LegendBox color="bg-emerald-500" label="真に効く変数を発見" />
              <LegendBox color="bg-rose-500" label="誤って選択" />
              <LegendBox
                color="border-2 border-zinc-500 border-dashed bg-transparent"
                label="真の係数"
              />
            </div>
          </div>
          <svg viewBox={`0 0 ${chartW} ${chartH}`} className="w-full h-auto">
            <line
              x1={centerX}
              y1={10}
              x2={centerX}
              y2={chartH - 20}
              stroke="currentColor"
              strokeWidth={1}
              className="text-zinc-400 dark:text-zinc-600"
            />
            {log.featureKeys.map((key, i) => {
              const y0 = 10 + i * rowH;
              const yMid = y0 + rowH / 2;
              const bVal = beta[i];
              const tVal = log.trueBetaStd[i];
              const isTrue = trueSet.has(i);
              const isSelected = Math.abs(bVal) > 1e-6;

              let fill = "fill-zinc-300 dark:fill-zinc-700";
              if (isSelected && isTrue) fill = "fill-emerald-500";
              else if (isSelected && !isTrue) fill = "fill-rose-500";

              const barW = Math.abs(xScale(bVal));
              const barX = bVal >= 0 ? centerX : centerX - barW;

              const tBarW = Math.abs(xScale(tVal));
              const tBarX = tVal >= 0 ? centerX : centerX - tBarW;

              return (
                <g key={key}>
                  <text
                    x={labelW - 10}
                    y={yMid + 4}
                    textAnchor="end"
                    fontSize={11}
                    className="fill-zinc-700 dark:fill-zinc-300"
                  >
                    {log.featureLabels[i]}
                  </text>
                  {isSelected && (
                    <rect
                      x={barX}
                      y={y0 + 6}
                      width={barW}
                      height={rowH - 12}
                      className={fill}
                      rx={2}
                    />
                  )}
                  {Math.abs(tVal) > 1e-6 && (
                    <rect
                      x={tBarX - 1}
                      y={y0 + 5}
                      width={tBarW + 2}
                      height={rowH - 10}
                      fill="none"
                      stroke="currentColor"
                      strokeWidth={1.2}
                      strokeDasharray="3 2"
                      className="text-zinc-700 dark:text-zinc-300"
                    />
                  )}
                </g>
              );
            })}
          </svg>
        </section>

        <section className="bg-white dark:bg-zinc-900 rounded-lg border border-zinc-200 dark:border-zinc-800 p-5">
          <h2 className="text-base font-medium mb-3">
            LASSO が発見した支配要因 ({discovered.length} 個)
          </h2>
          {discovered.length === 0 ? (
            <p className="text-sm text-zinc-500">
              λ が大きすぎます。全ての係数が 0 になりました。
            </p>
          ) : (
            <ol className="flex flex-col gap-2">
              {discovered.slice(0, 10).map((r, idx) => {
                const isTrue = trueSet.has(r.i);
                return (
                  <li key={r.i} className="flex items-center gap-3 text-sm">
                    <span className="text-zinc-500 w-6 tabular-nums">
                      #{idx + 1}
                    </span>
                    <span
                      className={`inline-block w-2 h-2 rounded-full ${
                        isTrue ? "bg-emerald-500" : "bg-rose-500"
                      }`}
                    />
                    <span className="flex-1">{r.label}</span>
                    <span className="font-mono tabular-nums text-xs text-zinc-600 dark:text-zinc-400">
                      β = {r.b > 0 ? "+" : ""}
                      {r.b.toFixed(2)}
                    </span>
                  </li>
                );
              })}
            </ol>
          )}
        </section>

        <section className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <StatCard
            label="選択された変数"
            value={`${discovered.length} / ${log.p}`}
            hint="β ≠ 0 の個数"
          />
          <StatCard
            label="正しく発見"
            value={`${truePositives} / ${trueNonZero.length}`}
            hint="true positive"
            tone="ok"
          />
          <StatCard
            label="誤って選択"
            value={`${falsePositives}`}
            hint="false positive"
            tone={falsePositives > 0 ? "warn" : "ok"}
          />
          <StatCard
            label="学習 RMSE"
            value={`${rmse.toFixed(1)} ms`}
            hint="予測誤差 (小さいほど良)"
          />
        </section>

        <section className="bg-white dark:bg-zinc-900 rounded-lg border border-zinc-200 dark:border-zinc-800 p-5 text-sm leading-6">
          <h2 className="text-base font-medium mb-2">読み取りポイント</h2>
          <ul className="list-disc pl-5 space-y-1 text-zinc-700 dark:text-zinc-300">
            <li>
              真の支配要因は{" "}
              <b>GPU 使用率 / slot 稼働率 / 入力トークン数 / 出力トークン数</b>{" "}
              の 4 つ。データ生成に使った真の係数に対して、LASSO が適切に復元できれば緑バーが破線と一致します。
            </li>
            <li>
              <b>λ = 0</b> (通常の最小二乗): 全 {log.p}{" "}
              個の変数に小さな係数が付き、何が重要か判別困難。
            </li>
            <li>
              <b>λ を上げる</b>: 無関係なメトリクス (CPU%, 時刻, temperature など)
              が次々と 0 に落ちる。本当に監視すべき指標だけが残ります。
            </li>
            <li>
              <b>業務応用</b>: 20〜30 メトリクスを監視するダッシュボードから、「レイテンシー劣化を支配する 3〜4 個」に絞ってアラート設計ができます。
            </li>
          </ul>
        </section>

        <footer className="text-xs text-zinc-500 pb-4">
          n = {N} リクエスト, p = {log.p} メトリクス, 真の非ゼロ ={" "}
          {trueNonZero.length} 個, λ_max = {lMax.toFixed(2)}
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
