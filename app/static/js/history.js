"use strict";
const byId = id => document.getElementById(id);
const historyData = JSON.parse(byId("history").textContent);
const cursor = byId("cursor");
const run = byId("run");
const format = (key, value) => key.includes("accuracy")
  ? (100 * value).toFixed(2) + "%" : value.toFixed(4);

function chart(rows, key, index) {
  const svg = byId(key + "-chart");
  const fields = [key];
  if (rows[0]["val_" + key] !== undefined) fields.push("val_" + key);
  const limit = key === "accuracy" ? 1 : Math.ceil(2 * Math.max(...rows.flatMap(row => fields.map(f => row[f])))) / 2;
  const x = i => 48 + i * 540 / (rows.length - 1);
  const y = value => 124 - 110 * value / limit;
  let markup = "";
  for (let i = 0; i <= 4; i++) {
    const v = i * limit / 4;
    const tick = key === "accuracy" ? v * 100 + "%" : v.toFixed(2);
    markup += `<path d="M48 ${y(v)}H588" stroke="#dee7eb"/><text x="40" y="${y(v)+4}" text-anchor="end">${tick}</text>`;
  }
  markup += `<path d="M${x(index)} 10V124" stroke="#789399" stroke-dasharray="3 3"/>`;
  fields.forEach((field, j) => {
    const color = j ? "#8651c5" : "#00887b";
    const points = rows.map((row,i) => x(i) + "," + y(row[field])).join(" ");
    markup += `<polyline points="${points}" fill="none" stroke="${color}" stroke-width="2.6" stroke-linejoin="round"/>
      <circle cx="${x(index)}" cy="${y(rows[index][field])}" r="5" fill="${color}" stroke="white"/>`;
  });
  svg.innerHTML = markup;
  byId(key + "-value").textContent = fields.map(f => format(f, rows[index][f])).join("  /  ");
}

function inspectEpoch() {
  const rows = historyData[run.value];
  const index = Number(cursor.value) - 1;
  byId("epoch").textContent = cursor.value + " / " + rows.length;
  for (const key of ["loss","accuracy"]) {
    byId(key).textContent = format(key, rows[index][key]);
    chart(rows, key, index);
  }
}

function selectRun() {
  const rows = historyData[run.value];
  const full = run.value === "full";
  cursor.max = rows.length;
  cursor.value = rows.length;
  byId("last").textContent = rows.length;
  byId("size").textContent = (full ? historyData.training_size : historyData.preliminary_train).toLocaleString("en-US");
  byId("validation").hidden = full;
  byId("note").textContent = full
    ? "No validation split. Early stopping monitored training accuracy. The last epoch was saved."
    : `Validation set · ${historyData.preliminary_validation} images. The final logged epoch shows ${format("accuracy", rows.at(-1).val_accuracy)} validation accuracy. A separate reload evaluation reports ${format("accuracy",historyData.evaluation)}. The notebook does not resolve this discrepancy.`;
  const fields = Object.keys(rows[0]);
  byId("epochs").innerHTML = "<tr>" + fields.map(f => "<th>" + f + "</th>").join("") + "</tr>" +
    rows.map(row => "<tr>" + fields.map(f => "<td>" + (f === "epoch" ? row[f] : format(f,row[f])) + "</td>").join("") + "</tr>").join("");
  inspectEpoch();
}

for (const svg of document.querySelectorAll(".chart svg")) {
  svg.addEventListener("pointermove", event => {
    const point = new DOMPoint(event.clientX,event.clientY).matrixTransform(svg.getScreenCTM().inverse());
    cursor.value = Math.round(1 + (point.x - 48) / 540 * (cursor.max - 1));
    inspectEpoch();
  });
}
run.addEventListener("change", selectRun);
cursor.addEventListener("input", inspectEpoch);
selectRun();
