export type Dataset = {
  X: number[][];
  y: number[];
  trueBeta: number[];
  n: number;
  p: number;
};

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

function gaussian(rand: () => number): number {
  const u1 = Math.max(rand(), 1e-12);
  const u2 = rand();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function generateDataset(
  n: number,
  p: number,
  activeIndices: number[],
  activeCoefs: number[],
  noise: number,
  seed: number,
): Dataset {
  const rand = mulberry32(seed);
  const X: number[][] = Array.from({ length: n }, () =>
    Array.from({ length: p }, () => gaussian(rand)),
  );

  for (let j = 0; j < p; j++) {
    let mean = 0;
    for (let i = 0; i < n; i++) mean += X[i][j];
    mean /= n;
    let varSum = 0;
    for (let i = 0; i < n; i++) varSum += (X[i][j] - mean) ** 2;
    const std = Math.sqrt(varSum / n) || 1;
    for (let i = 0; i < n; i++) X[i][j] = (X[i][j] - mean) / std;
  }

  const trueBeta = new Array<number>(p).fill(0);
  activeIndices.forEach((idx, k) => {
    trueBeta[idx] = activeCoefs[k];
  });

  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    let yi = 0;
    for (let j = 0; j < p; j++) yi += X[i][j] * trueBeta[j];
    yi += gaussian(rand) * noise;
    y.push(yi);
  }

  let yMean = 0;
  for (let i = 0; i < n; i++) yMean += y[i];
  yMean /= n;
  for (let i = 0; i < n; i++) y[i] -= yMean;

  return { X, y, trueBeta, n, p };
}

export function lassoCoordinateDescent(
  data: Dataset,
  lambda: number,
  maxIter = 500,
  tol = 1e-6,
): number[] {
  const { X, y, n, p } = data;
  const beta = new Array<number>(p).fill(0);
  const r = y.slice();
  const colNormSq = new Array<number>(p).fill(0);
  for (let j = 0; j < p; j++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += X[i][j] * X[i][j];
    colNormSq[j] = s;
  }

  for (let iter = 0; iter < maxIter; iter++) {
    let maxDiff = 0;
    for (let j = 0; j < p; j++) {
      const old = beta[j];
      if (old !== 0) {
        for (let i = 0; i < n; i++) r[i] += X[i][j] * old;
      }
      let rho = 0;
      for (let i = 0; i < n; i++) rho += X[i][j] * r[i];
      rho /= n;

      const threshold = lambda;
      let next = 0;
      if (rho > threshold) next = rho - threshold;
      else if (rho < -threshold) next = rho + threshold;
      next *= n / colNormSq[j];

      beta[j] = next;
      if (next !== 0) {
        for (let i = 0; i < n; i++) r[i] -= X[i][j] * next;
      }
      const d = Math.abs(next - old);
      if (d > maxDiff) maxDiff = d;
    }
    if (maxDiff < tol) break;
  }

  return beta;
}

export function lambdaMax(data: Dataset): number {
  const { X, y, n, p } = data;
  let max = 0;
  for (let j = 0; j < p; j++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += X[i][j] * y[i];
    const v = Math.abs(s) / n;
    if (v > max) max = v;
  }
  return max;
}

export function residualRmse(data: Dataset, beta: number[]): number {
  const { X, y, n, p } = data;
  let sse = 0;
  for (let i = 0; i < n; i++) {
    let pred = 0;
    for (let j = 0; j < p; j++) pred += X[i][j] * beta[j];
    sse += (y[i] - pred) ** 2;
  }
  return Math.sqrt(sse / n);
}
