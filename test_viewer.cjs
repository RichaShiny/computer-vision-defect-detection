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
// Exercise the generated viewer controls without a browser or external packages.
const vm = require("node:vm");
vm.runInNewContext(
  fs
    .readFileSync("index.html", "utf8")
    .split("<script>")[1]
    .split("</script>")[0] +
    `
for(let part of ['bottle','transistor'])for(let method of ['DINOv2','RGB','Spatial'])for(let shots of ['1','4']){
nodes.part.value=part;nodes.method.value=method;nodes.shots.value=shots;init();
for(let [f,num] of [[1,metrics.defects-metrics.caught],[2,metrics.false],[3,metrics.caught],[4,metrics.good-metrics.false]]){
nodes.filter.selectedIndex=f;refresh();assert.equal(list.length,num);
if(num>1){nodes.next.onclick();assert.equal(index,1);nodes.prev.onclick();assert.equal(index,0)}
}
nodes.cut.value=0;refresh();assert.equal(list.length,0);
nodes.reset.onclick();assert.equal(list.length,metrics.good-metrics.false)
}
console.log('12 configurations passed')`,
  { document, Image, nodes, assert, console },
);
