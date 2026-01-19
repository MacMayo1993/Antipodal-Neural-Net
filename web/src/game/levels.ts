/**
 * Level definitions for Seam Weaver game
 *
 * Each level is a puzzle that teaches a specific concept about
 * seam-lattices, phase transitions, and critical phenomena.
 */

export interface Level {
  id: number;
  title: string;
  description: string;
  size: number;
  initialConflicts: number;
  maxMoves: number;
  recommendedKstar: number;
  antipodalConstraint: boolean;
  timeLimit?: number; // seconds, undefined = no limit
  seed?: number; // For reproducible level generation
  educationalHint: string;
  victoryMessage: string;
}

export const LEVELS: Level[] = [
  {
    id: 1,
    title: "First Contact",
    description: "Your first seam crossing. A small lattice with minimal conflict.",
    size: 8,
    initialConflicts: 2,
    maxMoves: 4,
    recommendedKstar: 0.721,
    antipodalConstraint: false,
    seed: 42,
    educationalHint: "Try clicking cells that disagree with their neighbors. Watch how changes cascade when you hit 'Evolve'.",
    victoryMessage: "Perfect! You've crossed your first seam. Notice how a few strategic flips led to global coherence. This is the power of cascade dynamics.",
  },
  {
    id: 2,
    title: "The Subcritical Trap",
    description: "What happens when k* is too low? Local fixes won't spread globally.",
    size: 10,
    initialConflicts: 4,
    maxMoves: 3,
    recommendedKstar: 0.4,
    antipodalConstraint: false,
    seed: 123,
    educationalHint: "Set k* below 0.5. Notice how flips don't propagate far - you're stuck in the subcritical regime. Now try raising k* toward 0.721 and watch the difference.",
    victoryMessage: "You discovered the subcritical regime! Below k* ≈ 0.721, cascades die out quickly. You need to be near the critical point for global changes.",
  },
  {
    id: 3,
    title: "Supercritical Chaos",
    description: "Too much connectivity causes uncontrollable cascades.",
    size: 12,
    initialConflicts: 3,
    maxMoves: 5,
    recommendedKstar: 0.95,
    antipodalConstraint: false,
    seed: 456,
    educationalHint: "Try setting k* above 0.9. Every flip triggers massive cascades that may overshoot the target. The supercritical regime is powerful but unpredictable.",
    victoryMessage: "You tamed the chaos! Above k* ≈ 0.721, cascades can become explosive. The trick is finding the balance at the critical threshold.",
  },
  {
    id: 4,
    title: "Critical Balance",
    description: "Find the sweet spot where cascades are powerful yet controlled.",
    size: 14,
    initialConflicts: 6,
    maxMoves: 4,
    recommendedKstar: 0.721,
    antipodalConstraint: false,
    seed: 789,
    educationalHint: "This level is designed for k* ≈ 0.721. At this critical point, cascades exhibit scale-free behavior - neither dying out nor exploding uncontrollably.",
    victoryMessage: "Brilliant! You found k* ≈ 0.721, the critical threshold. Here, the system exhibits beautiful scale-free cascades with maximum information transfer.",
  },
  {
    id: 5,
    title: "Efficiency Challenge",
    description: "Achieve coherence with minimal interventions.",
    size: 16,
    initialConflicts: 8,
    maxMoves: 3,
    recommendedKstar: 0.721,
    antipodalConstraint: false,
    seed: 1011,
    educationalHint: "You have very few moves. Choose your flips wisely - target cells where cascades will naturally resolve conflicts. Let the critical dynamics do the work.",
    victoryMessage: "Masterful! Minimum Description Length (MDL) principle in action: you found the most efficient path to coherence by leveraging natural cascade dynamics.",
  },
  {
    id: 6,
    title: "Antipodal Symmetry",
    description: "Now your actions affect opposite points on the toroidal lattice.",
    size: 16,
    initialConflicts: 4,
    maxMoves: 5,
    recommendedKstar: 0.721,
    antipodalConstraint: true,
    seed: 1213,
    educationalHint: "When you flip a cell, its antipodal partner (opposite point on the torus) also flips. This is like the Z₂ symmetry in the neural network model.",
    victoryMessage: "You mastered antipodal constraints! This reflects the Z₂ symmetry where models related by sign flip are equivalent - the core insight behind seam theory.",
  },
  {
    id: 7,
    title: "Parity Energy",
    description: "Watch the parity meter. Victory requires crossing from high to low parity.",
    size: 18,
    initialConflicts: 10,
    maxMoves: 6,
    recommendedKstar: 0.721,
    antipodalConstraint: false,
    seed: 1415,
    educationalHint: "Parity energy measures distance from coherence. High parity = far from seam. Watch it drop sharply when you trigger a successful cascade at k* ≈ 0.721.",
    victoryMessage: "You crossed the seam! The sharp drop in parity energy marks an irreversible phase transition - the 'aha moment' where understanding crystallizes.",
  },
  {
    id: 8,
    title: "Bias Exploration",
    description: "Use the bias control to prefer one state over another.",
    size: 16,
    initialConflicts: 8,
    maxMoves: 4,
    recommendedKstar: 0.721,
    antipodalConstraint: false,
    seed: 1617,
    educationalHint: "Adjust the bias slider. Positive bias favors +1 (blue), negative favors -1 (red). This represents domain-specific asymmetry like bullish vs bearish regimes.",
    victoryMessage: "Excellent use of bias! In real applications, bias represents prior knowledge about which regime is more likely - like market trends or neuronal polarity.",
  },
  {
    id: 9,
    title: "The Time Gauntlet",
    description: "Fast-paced challenge. Achieve coherence before time runs out.",
    size: 20,
    initialConflicts: 12,
    maxMoves: 5,
    recommendedKstar: 0.721,
    antipodalConstraint: true,
    timeLimit: 60,
    seed: 1819,
    educationalHint: "Speed matters! Make quick decisions and trust the cascade dynamics. Keep k* near 0.721 for reliable propagation.",
    victoryMessage: "Lightning fast! You've internalized the critical threshold. Your intuition for seam dynamics is sharp.",
  },
  {
    id: 10,
    title: "Grand Seam Crossing",
    description: "The ultimate challenge. Large lattice, strict constraints, antipodal symmetry.",
    size: 24,
    initialConflicts: 15,
    maxMoves: 4,
    recommendedKstar: 0.721,
    antipodalConstraint: true,
    seed: 2021,
    educationalHint: "This is it - the culmination of everything you've learned. Use k* ≈ 0.721, think about parity energy, leverage antipodal symmetry, and choose your moves wisely.",
    victoryMessage: "🎉 SEAM MASTER! You've conquered the grand challenge. You now deeply understand phase transitions, critical thresholds, and the power of seam-lattice dynamics. This intuition translates directly to neural regime-switching models!",
  },
];

/**
 * Get level by ID
 */
export function getLevelById(id: number): Level | undefined {
  return LEVELS.find(level => level.id === id);
}

/**
 * Get next level
 */
export function getNextLevel(currentId: number): Level | undefined {
  return LEVELS.find(level => level.id === currentId + 1);
}

/**
 * Calculate stars earned for a level (1-3 based on performance)
 */
export function calculateStars(
  level: Level,
  movesUsed: number,
  timeUsed?: number
): number {
  let stars = 1; // Completion = 1 star

  // 2 stars for efficient move usage
  if (movesUsed <= Math.ceil(level.maxMoves * 0.7)) {
    stars = 2;
  }

  // 3 stars for optimal performance
  if (movesUsed <= Math.ceil(level.maxMoves * 0.5)) {
    stars = 3;
  }

  // Time bonus (if level has time limit)
  if (level.timeLimit && timeUsed) {
    if (timeUsed <= level.timeLimit * 0.5) {
      stars = Math.max(stars, 3);
    }
  }

  return stars;
}
