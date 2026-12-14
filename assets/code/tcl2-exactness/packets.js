// Conditional oscillator trajectories in dimensionless coherent-state coordinates.
(() => {
  const figure = document.getElementById("packets");
  const canvas = figure.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  const slider = figure.querySelector("input");
  const output = figure.querySelector("output");
  const g = 0.6;
  const omega = 1;
  const radius = g / omega;

  function draw() {
    const phase = Number(slider.value) * Math.PI;
    const x = radius * (Math.cos(phase) - 1);
    const y = -radius * Math.sin(phase);
    const coherence = Math.exp(-2 * (x*x + y*y));
    const width = canvas.clientWidth;
    const height = width * 0.64;
    const scale = devicePixelRatio || 1;
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    ctx.scale(scale, scale);
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, width, height);
    ctx.translate(width / 2, height / 2);
    const unit = width / 3.2;
    ctx.strokeStyle = "#bbc7d1";
    ctx.beginPath();
    ctx.moveTo(12 - width / 2, 0);
    ctx.lineTo(width / 2 - 12, 0);
    ctx.moveTo(0, 8 - height / 2);
    ctx.lineTo(0, height / 2 - 8);
    ctx.stroke();
    ctx.fillStyle = "#526271";
    ctx.font = width < 440 ? "12px sans-serif" : "15px sans-serif";
    ctx.fillText("Im α", 7, 19 - height / 2);
    ctx.textAlign = "right";
    ctx.fillText("Re α", width / 2 - 5, -12);

    for (const sign of [1, -1]) {
      const color = sign === 1 ? "#00768a" : "#c34d16";
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.arc(-sign * radius * unit, 0, radius * unit, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(sign * x * unit, -sign * y * unit, sign === 1 ? 8 : 5, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
    }
    output.textContent = "ωt = " + Number(slider.value).toFixed(2) + "π   ·   f(t) = " + coherence.toFixed(4);
    slider.setAttribute("aria-valuetext", output.textContent);
  }

  figure.hidden = false;
  slider.addEventListener("input", draw);
  new ResizeObserver(draw).observe(figure);
  draw();
})();
