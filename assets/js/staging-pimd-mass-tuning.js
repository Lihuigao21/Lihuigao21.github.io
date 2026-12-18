/* Exact harmonic propagation with independent Maxwell momenta at each step.
   Run with Node for the three examples or load as a browser script. */
(() => {
  "use strict";

  function sampleCost(ratio, scale) {
    const softMass = scale;
    const stiffMass = scale * ratio;
    const softOmega = Math.sqrt(1 / softMass);
    const stiffOmega = Math.sqrt(100 / stiffMass);
    const h = 1 / Math.max(softOmega, stiffOmega);
    const softPhase = h * softOmega;
    const stiffPhase = h * stiffOmega;
    const rho = Math.cos(softPhase) ** 2;
    return { softMass, stiffMass, h, softPhase, stiffPhase, rho, g: (1 + rho) / (1 - rho) };
  }

  if (typeof document === "undefined") {
    module.exports = sampleCost;
    if (require.main === module) {
      console.table([[1, 1], [1, 4], [100, 1]].map(args => sampleCost(...args)));
    }
    return;
  }

  const plot = document.querySelector("#mass-probe");
  if (!plot) return;
  const ratio = plot.querySelector("#mass-ratio");
  const four = plot.querySelector("#mass-four");
  const display = (key, val) => { plot.querySelector("[data-mass=" + key + "]").textContent = val; };

  function render() {
    const r = Number(ratio.value);
    const scale = four.checked ? 4 : 1;
    const s = sampleCost(r, scale);
    display("ratio", r);
    display("masses", "(" + s.softMass + ", " + s.stiffMass + ")");
    display("h", s.h.toFixed(3));
    display("rho", s.rho.toFixed(4));
    display("cost", s.g.toFixed(2));
    for (const key of ["softPhase", "stiffPhase"]) {
      display(key, s[key].toFixed(3));
      plot.querySelector("[data-bar=" + key + "]").style.width = (100 * s[key]) + "%";
    }
  }

  ratio.addEventListener("input", render);
  four.addEventListener("change", render);
  for (const button of plot.querySelectorAll("[data-set]")) {
    button.addEventListener("click", () => {
      ratio.value = button.dataset.set;
      four.checked = button.dataset.all === "4";
      render();
    });
  }
  plot.querySelector("[data-controls]").hidden = false;
  render();
})();
