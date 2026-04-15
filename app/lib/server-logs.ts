function mulberry32(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rand: () => number, mean = 0, std = 1): number {
  const u1 = Math.max(rand(), 1e-12);
  const u2 = rand();
  return mean + std * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function clamp(v: number, lo: number, hi: number) {
  return Math.max(lo, Math.min(hi, v));
}

export const FEATURE_DEFS = [
  { key: "cpu_pct", label: "CPU使用率 (%)" },
  { key: "memory_pct", label: "メモリ使用率 (%)" },
  { key: "gpu_pct", label: "GPU使用率 (%)" },
  { key: "disk_pct", label: "ディスク使用率 (%)" },
  { key: "network_rx_mbps", label: "ネットワーク RX (Mbps)" },
  { key: "network_tx_mbps", label: "ネットワーク TX (Mbps)" },
  { key: "slots_active_ratio", label: "slot 稼働率" },
  { key: "concurrent_loads", label: "同時リクエスト数" },
  { key: "prompt_tokens", label: "入力トークン数" },
  { key: "completion_tokens", label: "出力トークン数" },
  { key: "max_tokens", label: "max_tokens 設定" },
  { key: "recent_avg_tps", label: "直近 TPS" },
  { key: "hour_of_day", label: "時刻 (hour)" },
  { key: "temperature", label: "temperature 設定" },
] as const;

export type FeatureKey = (typeof FEATURE_DEFS)[number]["key"];

export type LogRecord = Record<FeatureKey, number> & { duration_ms: number };

export type LogDataset = {
  records: LogRecord[];
  X: number[][];
  y: number[];
  trueBetaStd: number[];
  featureKeys: readonly FeatureKey[];
  featureLabels: readonly string[];
  n: number;
  p: number;
};

const TRUE_EFFECTS: Partial<Record<FeatureKey, number>> = {
  gpu_pct: 4.0,
  slots_active_ratio: 450,
  prompt_tokens: 0.12,
  completion_tokens: 1.6,
};

export function generateLogDataset(n: number, seed: number): LogDataset {
  const rand = mulberry32(seed);
  const records: LogRecord[] = [];

  for (let i = 0; i < n; i++) {
    const cpu_pct = clamp(gaussian(rand, 40, 18), 5, 98);
    const memory_pct = clamp(gaussian(rand, 65, 10), 30, 90);
    const gpu_pct = clamp(gaussian(rand, 55, 22), 5, 99);
    const disk_pct = clamp(gaussian(rand, 60, 5), 40, 75);
    const network_rx_mbps = Math.abs(gaussian(rand, 80, 60));
    const network_tx_mbps = Math.abs(gaussian(rand, 60, 50));
    const slots_active_ratio = clamp(rand(), 0.05, 1.0);
    const concurrent_loads = Math.floor(rand() * 8);
    const prompt_tokens = Math.floor(
      clamp(Math.exp(gaussian(rand, 6.5, 0.8)), 30, 5000),
    );
    const completion_tokens = Math.floor(
      clamp(Math.exp(gaussian(rand, 4.5, 0.7)), 10, 800),
    );
    const max_tokens = [128, 256, 512, 1024, 2048][Math.floor(rand() * 5)];
    const recent_avg_tps = clamp(gaussian(rand, 40, 15), 5, 100);
    const hour_of_day = Math.floor(rand() * 24);
    const temperature = clamp(rand() * 1.5, 0.1, 1.5);

    let duration_ms = 180;
    duration_ms += (TRUE_EFFECTS.gpu_pct ?? 0) * gpu_pct;
    duration_ms += (TRUE_EFFECTS.slots_active_ratio ?? 0) * slots_active_ratio;
    duration_ms += (TRUE_EFFECTS.prompt_tokens ?? 0) * prompt_tokens;
    duration_ms += (TRUE_EFFECTS.completion_tokens ?? 0) * completion_tokens;
    duration_ms += gaussian(rand, 0, 80);
    duration_ms = Math.max(50, duration_ms);

    records.push({
      cpu_pct,
      memory_pct,
      gpu_pct,
      disk_pct,
      network_rx_mbps,
      network_tx_mbps,
      slots_active_ratio,
      concurrent_loads,
      prompt_tokens,
      completion_tokens,
      max_tokens,
      recent_avg_tps,
      hour_of_day,
      temperature,
      duration_ms,
    });
  }

  const featureKeys = FEATURE_DEFS.map((d) => d.key) as readonly FeatureKey[];
  const p = featureKeys.length;
  const XRaw: number[][] = records.map((r) => featureKeys.map((k) => r[k]));

  const means = new Array<number>(p).fill(0);
  const stds = new Array<number>(p).fill(0);
  for (let j = 0; j < p; j++) {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += XRaw[i][j];
    means[j] = sum / n;
  }
  for (let j = 0; j < p; j++) {
    let s2 = 0;
    for (let i = 0; i < n; i++) s2 += (XRaw[i][j] - means[j]) ** 2;
    stds[j] = Math.sqrt(s2 / n) || 1;
  }
  const X: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: p }, (_, j) => (XRaw[i][j] - means[j]) / stds[j]),
  );

  const yRaw = records.map((r) => r.duration_ms);
  let yMean = 0;
  for (const v of yRaw) yMean += v;
  yMean /= n;
  const y = yRaw.map((v) => v - yMean);

  const trueBetaStd = featureKeys.map((k, j) => {
    const eff = TRUE_EFFECTS[k] ?? 0;
    return eff * stds[j];
  });

  const featureLabels = FEATURE_DEFS.map((d) => d.label);

  return { records, X, y, trueBetaStd, featureKeys, featureLabels, n, p };
}
