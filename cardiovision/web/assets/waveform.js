export function plotWaveform(canvas, samples) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  const context = canvas.getContext("2d");
  if (!context || !width || !height) return;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  context.scale(ratio, ratio);
  const peak = (Math.ceil(Math.max(...samples.map(Math.abs)) * 10) + 1) / 10;
  const heightFor = (value) => (1 - value / peak) * height / 2;

  context.strokeStyle = "#38302f";
  context.lineWidth = 1;
  context.beginPath();
  for (let second = 0; second <= 10; second++) {
    const x = (second / 10) * width;
    context.moveTo(x, 0);
    context.lineTo(x, height);
  }
  for (let fraction = -1; fraction <= 1; fraction += 0.25) {
    const y = heightFor(fraction * peak);
    context.moveTo(0, y);
    context.lineTo(width, y);
  }
  context.stroke();

  context.strokeStyle = "#ff6e61";
  context.lineWidth = 1.5;
  context.beginPath();
  context.moveTo(0, heightFor(samples[0]));
  for (let index = 1; index < samples.length; index++) {
    context.lineTo(index / samples.length * width, heightFor(samples[index]));
  }
  context.stroke();
  return peak;
}
