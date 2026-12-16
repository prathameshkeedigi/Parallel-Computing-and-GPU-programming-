// Same rule as core/captions.fmt: two decimals, trailing zeros dropped.
export const fmt = (x: number) => x.toFixed(2).replace(/\.?0+$/, "");
