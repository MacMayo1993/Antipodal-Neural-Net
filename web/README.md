# Seam Weaver 🎮

**An interactive game for learning about seam-lattices, phase transitions, and critical thresholds**

[![Play Now](https://img.shields.io/badge/Play-Now-blue?style=for-the-badge)](https://macmayo1993.github.io/Antipodal-Neural-Net/)

## What is Seam Weaver?

Seam Weaver is an educational puzzle game that makes abstract concepts from phase transition theory and neural network dynamics tangible through interactive gameplay. Players manipulate a toroidal lattice of ±1 spins, discovering the power of critical phenomena through hands-on experimentation.

### Key Learning Objectives

- **Critical Thresholds (k* ≈ 0.721)**: Discover the phase boundary where systems exhibit scale-free behavior
- **Subcritical vs Supercritical Regimes**: Feel the difference between damped local changes and explosive global cascades
- **Parity Energy**: Understand distance from coherence as a Z₂ symmetry measure
- **Cascade Dynamics**: Witness how minimal interventions can trigger system-wide transformations
- **Antipodal Symmetry**: Explore toroidal geometry and sign-flip invariance

## Game Mechanics

### Objective
Achieve **100% coherence** (all cells in the same state) with limited moves by leveraging cascade dynamics at the critical threshold.

### Controls

- **Click cells** to flip them (+1 ↔ -1) — each flip costs 1 move
- **Adjust k*** slider to control cascade propagation threshold
- **Set temperature** to control randomness (lower = more deterministic)
- **Set bias** to prefer +1 (blue) or -1 (red) states
- **Click "Evolve Lattice"** to trigger a cascade propagation step

### The Three Regimes

| Regime | k* Range | Behavior |
|--------|----------|----------|
| **Subcritical** | < 0.721 | Cascades die out quickly. Local fixes don't spread. |
| **Critical** | ≈ 0.721 | Scale-free cascades. Optimal information transfer. |
| **Supercritical** | > 0.721 | Explosive cascades. Hard to control. |

## Levels

The game features **10 progressively challenging levels** that teach different concepts:

1. **First Contact** - Introduction to basic mechanics
2. **The Subcritical Trap** - Discover what happens when k* is too low
3. **Supercritical Chaos** - Experience uncontrolled cascades
4. **Critical Balance** - Find the sweet spot at k* ≈ 0.721
5. **Efficiency Challenge** - Minimize moves by leveraging cascades
6. **Antipodal Symmetry** - Master toroidal constraints
7. **Parity Energy** - Watch the phase transition "aha moment"
8. **Bias Exploration** - Use asymmetry to guide outcomes
9. **The Time Gauntlet** - Fast-paced decision making
10. **Grand Seam Crossing** - Ultimate challenge combining all concepts

## Connection to Research

Seam Weaver is based on **Antipodal Neural Networks** research, where:

- **Lattice cells** represent neural network states
- **k*** is the phase boundary in model space
- **Cascades** model how regime shifts propagate through network layers
- **Parity energy** measures Z₂ symmetry breaking (odd vs even channel activation)
- **Coherence** represents model convergence to a stable regime

The game provides visceral intuition for:
- **Seam-gating mechanisms** in RNNs
- **MDL-optimal phase transitions** (Minimum Description Length)
- **Forward/backward model balance** at critical points
- **Irreversible "understanding" moments** in learning systems

## Development

### Prerequisites

- Node.js 18+ and npm

### Install Dependencies

```bash
cd web
npm install
```

### Run Development Server

```bash
npm run dev
```

Visit `http://localhost:3000` to play the game locally.

### Build for Production

```bash
npm run build
```

The built files will be in `web/dist/`.

### Deploy to GitHub Pages

```bash
npm run deploy
```

## Architecture

### Tech Stack

- **React 18** - UI framework
- **TypeScript** - Type safety
- **Vite** - Build tool
- **Canvas API** - Lattice rendering

### Project Structure

```
web/
├── src/
│   ├── game/
│   │   ├── Lattice.ts           # Core lattice data structure
│   │   ├── LatticeSimulator.ts  # Cascade dynamics engine
│   │   └── levels.ts            # Level definitions
│   ├── components/
│   │   ├── LatticeCanvas.tsx    # Canvas renderer
│   │   ├── GameControls.tsx     # UI controls
│   │   ├── VictoryOverlay.tsx   # Success screen
│   │   └── TutorialOverlay.tsx  # How-to-play guide
│   ├── styles/
│   │   └── game.css             # All styling
│   ├── App.tsx                  # Main game orchestration
│   └── main.tsx                 # Entry point
├── public/                       # Static assets
├── index.html
├── package.json
└── vite.config.ts
```

## Educational Use

Seam Weaver is designed for:

- **Machine learning courses** teaching neural network dynamics
- **Physics courses** covering phase transitions and critical phenomena
- **Self-study** for understanding complex systems behavior
- **Research presentations** to build intuition for seam-lattice theory

## Contributing

Contributions welcome! Ideas for new levels, improved visualizations, or educational enhancements are especially appreciated.

## License

MIT License - See parent directory LICENSE file.

## Acknowledgments

Based on research in **Antipodal Neural Networks with Z₂ Seam Gating** for regime-switching time series modeling.

## Play Now!

**[Launch Seam Weaver →](https://macmayo1993.github.io/Antipodal-Neural-Net/)**

---

*"Cross the seam. Achieve understanding."* ✨
