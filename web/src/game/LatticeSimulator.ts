/**
 * LatticeSimulator: Implements the seam-lattice dynamics and cascade mechanics
 *
 * Core game mechanics:
 * 1. Probabilistic flip propagation based on k* threshold
 * 2. Cascade detection and visualization
 * 3. Phase transition dynamics (subcritical/critical/supercritical)
 */

import { Lattice } from './Lattice';

export interface CascadeEvent {
  row: number;
  col: number;
  generation: number; // Which cascade generation (0 = initial, 1+ = propagated)
}

export interface SimulationResult {
  lattice: Lattice;
  cascadeEvents: CascadeEvent[];
  cascadeSize: number;
  energyChange: number;
}

export class LatticeSimulator {
  private kstar: number; // Critical threshold (≈0.721)
  private temperature: number; // Controls randomness (1/β in statistical mechanics)
  private bias: number; // Preference for +1 or -1 (-1 to +1)

  constructor(kstar: number = 0.721, temperature: number = 0.1, bias: number = 0) {
    this.kstar = kstar;
    this.temperature = temperature;
    this.bias = bias;
  }

  setKstar(value: number): void {
    this.kstar = Math.max(0, Math.min(1, value));
  }

  setTemperature(value: number): void {
    this.temperature = Math.max(0.001, value);
  }

  setBias(value: number): void {
    this.bias = Math.max(-1, Math.min(1, value));
  }

  /**
   * Execute one cascade step starting from triggered cells
   *
   * Algorithm:
   * 1. For each active cell, calculate local conflict energy
   * 2. If conflict exceeds threshold k*, propagate to neighbors
   * 3. Stochastic activation based on Boltzmann distribution
   * 4. Track cascade generations for visualization
   */
  cascade(lattice: Lattice, triggeredCells?: Array<{row: number, col: number}>): SimulationResult {
    const newLattice = lattice.clone();
    const cascadeEvents: CascadeEvent[] = [];
    const initialEnergy = lattice.calculateEnergy();

    // If no triggered cells provided, find all conflict cells
    if (!triggeredCells) {
      triggeredCells = lattice.getConflictCells();
    }

    // Initialize cascade with generation 0
    let activeCells = triggeredCells.map(cell => ({
      ...cell,
      generation: 0
    }));

    const flipped = new Set<string>(); // Track cells we've already flipped this cascade
    let generation = 0;
    const maxGenerations = 10; // Prevent infinite loops

    while (activeCells.length > 0 && generation < maxGenerations) {
      const nextGeneration: Array<{row: number, col: number, generation: number}> = [];

      for (const {row, col, generation: gen} of activeCells) {
        const cellKey = `${row},${col}`;

        // Skip if already flipped in this cascade
        if (flipped.has(cellKey)) continue;

        // Calculate local conflict
        const localConflict = this.calculateLocalConflict(newLattice, row, col);

        // Decide whether to flip based on k* threshold and temperature
        if (this.shouldFlip(localConflict)) {
          newLattice.flip(row, col);
          flipped.add(cellKey);
          cascadeEvents.push({row, col, generation: gen});

          // Propagate to neighbors for next generation
          const neighbors = [
            {row: row - 1, col},
            {row: row + 1, col},
            {row, col: col - 1},
            {row, col: col + 1},
          ];

          for (const neighbor of neighbors) {
            const nKey = `${neighbor.row},${neighbor.col}`;
            if (!flipped.has(nKey)) {
              nextGeneration.push({
                row: neighbor.row,
                col: neighbor.col,
                generation: gen + 1
              });
            }
          }
        }
      }

      activeCells = nextGeneration;
      generation++;
    }

    const finalEnergy = newLattice.calculateEnergy();

    return {
      lattice: newLattice,
      cascadeEvents,
      cascadeSize: cascadeEvents.length,
      energyChange: finalEnergy - initialEnergy,
    };
  }

  /**
   * Calculate local conflict measure for a cell
   *
   * Returns a value in [0, 1] where:
   * - 0 = perfect alignment with neighbors
   * - 1 = maximum conflict (all neighbors disagree)
   */
  private calculateLocalConflict(lattice: Lattice, row: number, col: number): number {
    const cell = lattice.get(row, col);

    const neighbors = [
      lattice.get(row - 1, col),
      lattice.get(row + 1, col),
      lattice.get(row, col - 1),
      lattice.get(row, col + 1),
    ];

    // Count disagreeing neighbors
    let disagreements = 0;
    for (const neighbor of neighbors) {
      if (cell * neighbor < 0) {
        disagreements++;
      }
    }

    return disagreements / neighbors.length;
  }

  /**
   * Decide whether to flip a cell based on conflict and k* threshold
   *
   * Uses Boltzmann-style probability with k* as critical threshold:
   * - Below k*: unlikely to flip (subcritical regime)
   * - At k*: critical point (scale-free cascades)
   * - Above k*: highly likely to flip (supercritical regime)
   */
  private shouldFlip(conflict: number): boolean {
    // Effective threshold adjusted by bias
    const effectiveThreshold = this.kstar + this.bias * 0.2;

    // Distance from critical point
    const distance = conflict - effectiveThreshold;

    // Sigmoid activation with temperature control
    const probability = 1 / (1 + Math.exp(-distance / this.temperature));

    return Math.random() < probability;
  }

  /**
   * Run multiple cascade steps until equilibrium or max steps reached
   */
  evolveUntilStable(
    lattice: Lattice,
    maxSteps: number = 50
  ): { finalLattice: Lattice; steps: number; totalCascades: number } {
    let currentLattice = lattice.clone();
    let totalCascades = 0;

    for (let step = 0; step < maxSteps; step++) {
      const result = this.cascade(currentLattice);

      if (result.cascadeSize === 0) {
        // Equilibrium reached
        return {
          finalLattice: result.lattice,
          steps: step,
          totalCascades,
        };
      }

      currentLattice = result.lattice;
      totalCascades += result.cascadeSize;
    }

    return {
      finalLattice: currentLattice,
      steps: maxSteps,
      totalCascades,
    };
  }

  /**
   * Analyze cascade statistics for a given lattice state
   *
   * Useful for showing player feedback about their current state
   */
  analyzeLattice(lattice: Lattice): {
    coherence: number;
    parityEnergy: number;
    conflicts: number;
    energy: number;
    isResolved: boolean;
    distanceToSeam: number; // |parity - k*|
  } {
    const parityEnergy = lattice.calculateParityEnergy();
    const coherence = lattice.calculateCoherence();
    const conflicts = lattice.countConflicts();
    const energy = lattice.calculateEnergy();
    const isResolved = lattice.isResolved();
    const distanceToSeam = Math.abs(parityEnergy - this.kstar);

    return {
      coherence,
      parityEnergy,
      conflicts,
      energy,
      isResolved,
      distanceToSeam,
    };
  }

  /**
   * Create a lattice with controlled initial conflicts
   * Useful for level generation
   */
  static createLevelLattice(
    size: number,
    numConflictSeeds: number,
    seed?: number
  ): Lattice {
    // Start with uniform state
    const lattice = new Lattice(size, 'uniform');

    // Use seed for reproducibility if provided
    if (seed !== undefined) {
      Math.random = (() => {
        let s = seed;
        return () => {
          s = (s * 9301 + 49297) % 233280;
          return s / 233280;
        };
      })();
    }

    // Flip random cells to create conflict seeds
    for (let i = 0; i < numConflictSeeds; i++) {
      const row = Math.floor(Math.random() * size);
      const col = Math.floor(Math.random() * size);
      lattice.flip(row, col);
    }

    return lattice;
  }

  /**
   * Create an antipodal pair constraint
   * When one cell is flipped, its antipodal partner also flips
   *
   * Antipodal point in toroidal geometry: (row, col) ↔ (row + size/2, col + size/2)
   */
  static getAntipodalPair(
    size: number,
    row: number,
    col: number
  ): { row: number; col: number } | null {
    if (size % 2 !== 0) return null; // Only works for even-sized lattices

    const halfSize = size / 2;
    return {
      row: (row + halfSize) % size,
      col: (col + halfSize) % size,
    };
  }
}
