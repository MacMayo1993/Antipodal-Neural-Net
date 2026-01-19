/**
 * Lattice: Represents a toroidal (periodic boundary) 2D lattice of ±1 spins
 *
 * This is the core data structure for the Seam Weaver game, representing
 * a discrete cellular automaton where each cell can be in state +1 or -1.
 */

export class Lattice {
  public size: number;
  public cells: Int8Array; // ±1 values, stored in row-major order

  constructor(size: number, initialState?: 'random' | 'uniform' | Int8Array) {
    this.size = size;
    this.cells = new Int8Array(size * size);

    if (initialState instanceof Int8Array) {
      this.cells.set(initialState);
    } else if (initialState === 'random') {
      this.randomize();
    } else {
      // uniform: all +1
      this.cells.fill(1);
    }
  }

  /**
   * Get cell value at (row, col) with periodic boundary conditions
   */
  get(row: number, col: number): number {
    const r = ((row % this.size) + this.size) % this.size;
    const c = ((col % this.size) + this.size) % this.size;
    return this.cells[r * this.size + c];
  }

  /**
   * Set cell value at (row, col)
   */
  set(row: number, col: number, value: number): void {
    const r = ((row % this.size) + this.size) % this.size;
    const c = ((col % this.size) + this.size) % this.size;
    this.cells[r * this.size + c] = value as -1 | 1;
  }

  /**
   * Flip cell value at (row, col): +1 ↔ -1
   */
  flip(row: number, col: number): void {
    const r = ((row % this.size) + this.size) % this.size;
    const c = ((col % this.size) + this.size) % this.size;
    const idx = r * this.size + c;
    this.cells[idx] = -this.cells[idx] as -1 | 1;
  }

  /**
   * Randomize all cells to ±1 with equal probability
   */
  randomize(): void {
    for (let i = 0; i < this.cells.length; i++) {
      this.cells[i] = Math.random() < 0.5 ? -1 : 1;
    }
  }

  /**
   * Clone this lattice
   */
  clone(): Lattice {
    const cloned = new Lattice(this.size);
    cloned.cells.set(this.cells);
    return cloned;
  }

  /**
   * Calculate parity energy (odd-parity fraction)
   * In game terms: how far are we from perfect coherence?
   *
   * Returns value in [0, 1]:
   * - 0: perfect coherence (all same sign)
   * - 1: maximum conflict (antipodal pairs perfectly balanced)
   * - ~0.5: random/mixed state
   */
  calculateParityEnergy(): number {
    let negativeCount = 0;
    let positiveCount = 0;

    for (let i = 0; i < this.cells.length; i++) {
      if (this.cells[i] < 0) negativeCount++;
      else positiveCount++;
    }

    // Parity energy: fraction of minority state
    const total = this.cells.length;
    const minority = Math.min(negativeCount, positiveCount);
    return minority / total;
  }

  /**
   * Calculate coherence (0 to 1)
   * 1.0 = perfect agreement (all +1 or all -1)
   * 0.0 = maximum disagreement (50/50 split)
   */
  calculateCoherence(): number {
    return 1 - 2 * this.calculateParityEnergy();
  }

  /**
   * Count local conflicts: cells that disagree with majority of neighbors
   */
  countConflicts(): number {
    let conflicts = 0;

    for (let row = 0; row < this.size; row++) {
      for (let col = 0; col < this.size; col++) {
        const cell = this.get(row, col);

        // Von Neumann neighborhood (4 neighbors)
        const neighbors = [
          this.get(row - 1, col),
          this.get(row + 1, col),
          this.get(row, col - 1),
          this.get(row, col + 1),
        ];

        const neighborSum = neighbors.reduce((a, b) => a + b, 0);

        // Conflict if cell disagrees with majority of neighbors
        if (cell * neighborSum < 0) {
          conflicts++;
        }
      }
    }

    return conflicts;
  }

  /**
   * Calculate Hamiltonian (Ising model energy)
   * Lower energy = more aligned neighbors
   */
  calculateEnergy(): number {
    let energy = 0;

    for (let row = 0; row < this.size; row++) {
      for (let col = 0; col < this.size; col++) {
        const cell = this.get(row, col);

        // Only count right and down neighbors to avoid double counting
        const right = this.get(row, col + 1);
        const down = this.get(row + 1, col);

        // Ferromagnetic interaction: -J * s_i * s_j (J=1)
        energy -= cell * right;
        energy -= cell * down;
      }
    }

    return energy;
  }

  /**
   * Check if lattice is in a resolved state (all +1 or all -1)
   */
  isResolved(): boolean {
    const first = this.cells[0];
    for (let i = 1; i < this.cells.length; i++) {
      if (this.cells[i] !== first) return false;
    }
    return true;
  }

  /**
   * Get indices of all cells that conflict with their neighbors
   */
  getConflictCells(): Array<{row: number, col: number}> {
    const conflicts: Array<{row: number, col: number}> = [];

    for (let row = 0; row < this.size; row++) {
      for (let col = 0; col < this.size; col++) {
        const cell = this.get(row, col);

        const neighbors = [
          this.get(row - 1, col),
          this.get(row + 1, col),
          this.get(row, col - 1),
          this.get(row, col + 1),
        ];

        const neighborSum = neighbors.reduce((a, b) => a + b, 0);

        if (cell * neighborSum < 0) {
          conflicts.push({row, col});
        }
      }
    }

    return conflicts;
  }
}
