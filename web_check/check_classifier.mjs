// Checks that docs/classifier.js gives the same probabilities as Python.
// Run from the project folder:
//   node --experimental-default-type=module web_check/check_classifier.mjs
import { readFileSync } from "node:fs";
import { normalize, predict } from "../docs/classifier.js";

const model = JSON.parse(readFileSync("docs/assets/model.json"));
const rows = JSON.parse(readFileSync("web_check/check_rows.json"));
let worst = 0, agree = 0;
for (const r of rows) {
  const points = r.landmarks.map(([x, y, z]) => ({ x, y, z }));
  const js = predict(model, normalize(points, r.width, r.height));
  worst = Math.max(worst, ...js.map((p, i) => Math.abs(p - r.proba[i])));
  const top = (a) => a.indexOf(Math.max(...a));
  if (top(js) === top(r.proba)) agree++;
}
console.log(`${rows.length} rows, same top prediction: ${agree}/${rows.length}, largest probability difference: ${worst.toExponential(2)}`);
process.exit(worst < 1e-3 && agree === rows.length ? 0 : 1);
