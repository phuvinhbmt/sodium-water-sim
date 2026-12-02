# 3D Sodium + Water Reaction Simulator

Interactive 3D chemistry simulation built with Three.js, TypeScript, and custom GLSL shaders.

## Quick Start

```bash
npm install
npm run dev
```

## Features
- Realistic laboratory environment (lab bench, graduated borosilicate beaker, meniscus ring)
- Buoyancy & erratic hydrogen-gas propulsion skittering
- Vertex morphing from rough sodium cube to reflective molten sphere (> 97.8°C)
- Custom GLSL volumetric 3D flame shader with turbulent flickering & glowing embers
- Vertex-displaced 3D water surface waves & splash droplets with gravity arcs
- Phenolphthalein indicator color shift (clear to vibrant magenta as NaOH forms)
- Live telemetry HUD (temperature, remaining mass, pH, reaction equation)
