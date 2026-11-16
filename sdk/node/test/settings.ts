/**
 * Settings the service's suites hand to these tests (specs/0056, NODE-12);
 * each area's tests run only from the Rust test that starts its service.
 */

/** The test model is asked not to think, as the service's own SDK check does. */
export const NO_THINKING = { chat_template_kwargs: { enable_thinking: false } };

export function setting(name: string): string {
  const value = process.env[name];
  if (!value) {
    throw new Error(`${name} is not set; these tests are run by the service's Rust suites`);
  }
  return value;
}

export function cosine(left: number[], right: number[]): number {
  let dot = 0;
  let leftSquares = 0;
  let rightSquares = 0;
  left.forEach((value, index) => {
    const other = right[index] ?? Number.NaN;
    dot += value * other;
    leftSquares += value * value;
    rightSquares += other * other;
  });
  return dot / (Math.sqrt(leftSquares) * Math.sqrt(rightSquares));
}
