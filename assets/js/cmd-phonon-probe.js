// The static figure contains the z = 8 sample and remains useful offline.
(async function () {
  const probe = document.getElementById("phonon-probe");
  if (!probe) return;
  try {
    const response = await fetch(probe.dataset.source);
    if (!response.ok) return;
    const [header, ...lines] = (await response.text()).trim().split(/\r?\n/);
    const keys = header.split(",");
    const rows = lines.map(line => {
      const fields = line.split(",").map(Number);
      return Object.fromEntries(keys.map((key, i) => [key, fields[i]]));
    });
    if (rows.length !== 81 || rows.some((r, i) =>
      r.z !== i / 10 || !Object.values(r).every(Number.isFinite))) return;
    const input = probe.querySelector("#probe-range");
    const presets = probe.querySelectorAll("[data-z]");
    const bars = probe.querySelectorAll(".cmd-shares > div");
    const summary = probe.querySelector(".cmd-values");
    const sci = x => x.toExponential(3).replace("e-", "e−");
    function render() {
      const row = rows[Math.round(Number(input.value) * 10)];
      const orders = Array.from({ length: 20 }, (_, i) => row["exact_n" + (i + 1)]);
      const shares = [...orders.slice(0, 5), orders.slice(5).reduce((a, b) => a + b, 0)];
      const z = row.z.toFixed(1);
      const ratio = row.ratio.toPrecision(4);
      probe.querySelector("#probe-z").textContent = z;
      probe.querySelector("#probe-ratio").textContent = ratio;
      input.setAttribute("aria-valuetext", z + " times the bath frequency, rate ratio " + ratio);
      presets.forEach(b => b.setAttribute("aria-pressed", String(Number(b.dataset.z) === row.z)));
      bars.forEach((bar, i) => {
        const percent = 100 * shares[i];
        bar.querySelector("i").style.width = percent + "%";
        bar.lastElementChild.textContent = percent < 0.01 ? "<0.01%" : percent.toFixed(2) + "%";
      });
      summary.firstChild.textContent = "Scaled Kubo spectra at " + z;
      summary.children[0].textContent = "Quantum " + sci(row.kubo);
      summary.children[1].textContent = "CMD " + sci(row.cmd);
    }
    presets.forEach(button => button.addEventListener("click", () => {
      input.value = button.dataset.z;
      render();
    }));
    input.addEventListener("input", render);
    render();
    probe.querySelector(".cmd-controls").hidden = false;
  } catch {
    // The precomputed figure and the benchmark table require no network access.
  }
})();
