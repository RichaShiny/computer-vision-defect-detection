const fs = require("fs"),
  assert = require("assert");
const nodes = {
  part: { value: "bottle" },
  method: { value: "DINOv2" },
  shots: { value: "4" },
  filter: { selectedIndex: 0 },
};
const document = {
  getElementById: (id) => (nodes[id] ??= { style: {} }),
  querySelectorAll: () => [],
};
class Image {
  decode() {
    return Promise.resolve();
  }
}
// Keep boundary cases independent of the evaluation pipeline.
function fixture() {
  const summary = {};
  const cases = ["good", "good", "good", "crack", "crack", "crack"].map(
    (label) => ({ label }),
  );
  for (const method of ["DINOv2", "RGB", "Spatial"]) {
    for (const shots of [1, 4]) {
      const key = method + " / " + shots;
      const threshold = shots === 1 ? 0.5 : 0.7;
      // One good part and one defect sit exactly on the threshold.
      const scores = [0.1, threshold, 0.9, threshold, 0.8, 0.95];
      cases.forEach((item, i) => (item[key] = { score: scores[i] }));
      summary[key] = {
        threshold, good: 3, defects: 3, caught: 2, false: 1, hits: 1, auc: 0.5,
      };
    }
  }
  return { summary, cases, refs: ["", "", "", ""] };
}

const vm = require("node:vm");
const mode = process.argv[2] ?? (fs.existsSync("index.html") ? "--generated" : "--fixture");
assert.ok(["--generated", "--fixture"].includes(mode), "Use --generated or --fixture");
const html = mode === "--generated"
  ? fs.readFileSync("index.html", "utf8")
  : fs.readFileSync("viewer.html", "utf8").replace(
      "__PREDICTIONS__",
      JSON.stringify({ bottle: fixture(), transistor: fixture() }),
    );

function checkControls() {
  for (const part of ["bottle", "transistor"]) {
    for (const method of ["DINOv2", "RGB", "Spatial"]) {
      for (const shots of ["1", "4"]) {
        nodes.part.value = part;
        nodes.method.value = method;
        nodes.shots.value = shots;
        init();
        assert.equal(key, method + " / " + shots);
        assert.equal(group, data[part]);
        const expected = [
          metrics.defects + metrics.good,
          metrics.defects - metrics.caught,
          metrics.false,
          metrics.caught,
          metrics.good - metrics.false,
        ];
        expected.forEach((count, filter) => {
          nodes.filter.selectedIndex = filter;
          refresh();
          assert.equal(list.length, count);
          assert.equal(index, 0);
          assert.equal(nodes.next.disabled, count < 2);
          for (let i = 1; i < count; i++) {
            assert.ok(score(list[i - 1]) >= score(list[i]));
          }
          if (count > 1) {
            nodes.next.onclick();
            assert.equal(index, 1);
            nodes.prev.onclick();
            assert.equal(index, 0);
          }
        });
        nodes.cut.value = 0;
        refresh();
        assert.equal(list.length, 0);
        assert.equal(nodes.images.style.display, "none");
        nodes.reset.onclick();
        assert.equal(nodes.cut.value, metrics.threshold);
        assert.equal(list.length, metrics.good - metrics.false);
      }
    }
  }
}

vm.runInNewContext(
  html.split("<script>")[1].split("</script>")[0] + "\n(" + checkControls.toString() + ")();",
  { document, Image, nodes, assert, console },
);
console.log("12 viewer configurations passed", mode);
