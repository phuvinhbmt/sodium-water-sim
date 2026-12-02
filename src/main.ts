import { SodiumReactionSim } from './SodiumReactionSim';

const container = document.getElementById('canvas-container');
if (!container) throw new Error('Missing #canvas-container');

const tempEl = document.getElementById('hud-temp')!;
const massEl = document.getElementById('hud-mass')!;
const phEl = document.getElementById('hud-ph')!;
const stateEl = document.getElementById('hud-state')!;

const sim = new SodiumReactionSim(container, (telemetry) => {
  tempEl.textContent = `${telemetry.temperature.toFixed(1)} °C`;
  massEl.textContent = `${telemetry.mass.toFixed(2)} g`;
  phEl.textContent = telemetry.ph.toFixed(1);
  stateEl.textContent = telemetry.stateLabel;
});

sim.dropSodium(1.0);

document.getElementById('drop-small')?.addEventListener('click', () => sim.dropSodium(0.5));
document.getElementById('drop-medium')?.addEventListener('click', () => sim.dropSodium(1.0));
document.getElementById('drop-large')?.addEventListener('click', () => sim.dropSodium(1.8));
document.getElementById('reset-water')?.addEventListener('click', () => sim.resetWater());
