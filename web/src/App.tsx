import { useState, useEffect, useCallback } from 'react';
import { LatticeCanvas } from './components/LatticeCanvas';
import { GameControls } from './components/GameControls';
import { VictoryOverlay } from './components/VictoryOverlay';
import { TutorialOverlay } from './components/TutorialOverlay';
import { Lattice } from './game/Lattice';
import { LatticeSimulator, CascadeEvent } from './game/LatticeSimulator';
import { LEVELS, getLevelById, getNextLevel, calculateStars } from './game/levels';
import './styles/game.css';

function App() {
  // Level state
  const [currentLevelId, setCurrentLevelId] = useState(1);
  const currentLevel = getLevelById(currentLevelId)!;

  // Game state
  const [lattice, setLattice] = useState<Lattice>(() =>
    LatticeSimulator.createLevelLattice(
      currentLevel.size,
      currentLevel.initialConflicts,
      currentLevel.seed
    )
  );
  const [simulator] = useState(() =>
    new LatticeSimulator(currentLevel.recommendedKstar, 0.1, 0)
  );

  const [movesUsed, setMovesUsed] = useState(0);
  const [cascadeEvents, setCascadeEvents] = useState<CascadeEvent[]>([]);
  const [isEvolving, setIsEvolving] = useState(false);
  const [isVictory, setIsVictory] = useState(false);
  const [showTutorial, setShowTutorial] = useState(true);

  // Timer state
  const [timeElapsed, setTimeElapsed] = useState(0);
  const [timerActive, setTimerActive] = useState(false);

  // Control state
  const [kstar, setKstar] = useState(currentLevel.recommendedKstar);
  const [temperature, setTemperature] = useState(0.1);
  const [bias, setBias] = useState(0);

  // Victory stats
  const [victoryStats, setVictoryStats] = useState({
    kstarUsed: 0.721,
    cascadeSize: 0,
  });

  // Initialize level
  const initializeLevel = useCallback((levelId: number) => {
    const level = getLevelById(levelId);
    if (!level) return;

    const newLattice = LatticeSimulator.createLevelLattice(
      level.size,
      level.initialConflicts,
      level.seed
    );

    setLattice(newLattice);
    setMovesUsed(0);
    setCascadeEvents([]);
    setIsVictory(false);
    setTimeElapsed(0);
    setTimerActive(false);
    setKstar(level.recommendedKstar);
    setTemperature(0.1);
    setBias(0);
    simulator.setKstar(level.recommendedKstar);
    simulator.setTemperature(0.1);
    simulator.setBias(0);
  }, [simulator]);

  // Timer effect
  useEffect(() => {
    if (!timerActive || isVictory) return;

    const interval = setInterval(() => {
      setTimeElapsed(prev => {
        const next = prev + 1;

        // Check time limit
        if (currentLevel.timeLimit && next >= currentLevel.timeLimit) {
          setTimerActive(false);
          // Game over logic could go here
        }

        return next;
      });
    }, 1000);

    return () => clearInterval(interval);
  }, [timerActive, isVictory, currentLevel.timeLimit]);

  // Check victory condition
  useEffect(() => {
    if (lattice.isResolved() && !isVictory) {
      setIsVictory(true);
      setTimerActive(false);
      setVictoryStats({
        kstarUsed: kstar,
        cascadeSize: cascadeEvents.length,
      });
    }
  }, [lattice, isVictory, kstar, cascadeEvents.length]);

  // Handle cell click (nudge)
  const handleCellClick = (row: number, col: number) => {
    if (isVictory || movesUsed >= currentLevel.maxMoves) return;

    // Start timer on first move
    if (!timerActive) {
      setTimerActive(true);
    }

    const newLattice = lattice.clone();
    newLattice.flip(row, col);

    // Apply antipodal constraint if enabled
    if (currentLevel.antipodalConstraint) {
      const antipodalPair = LatticeSimulator.getAntipodalPair(
        currentLevel.size,
        row,
        col
      );
      if (antipodalPair) {
        newLattice.flip(antipodalPair.row, antipodalPair.col);
      }
    }

    setLattice(newLattice);
    setMovesUsed(prev => prev + 1);
    setCascadeEvents([]); // Clear cascade animation
  };

  // Handle evolve button
  const handleEvolve = () => {
    if (isEvolving || isVictory) return;

    // Start timer on first evolution
    if (!timerActive) {
      setTimerActive(true);
    }

    setIsEvolving(true);

    // Run cascade simulation
    setTimeout(() => {
      const result = simulator.cascade(lattice);
      setLattice(result.lattice);
      setCascadeEvents(result.cascadeEvents);
      setIsEvolving(false);
    }, 100);
  };

  // Handle parameter changes
  const handleKstarChange = (value: number) => {
    setKstar(value);
    simulator.setKstar(value);
  };

  const handleTemperatureChange = (value: number) => {
    setTemperature(value);
    simulator.setTemperature(value);
  };

  const handleBiasChange = (value: number) => {
    setBias(value);
    simulator.setBias(value);
  };

  // Handle reset
  const handleReset = () => {
    initializeLevel(currentLevelId);
  };

  // Handle next level
  const handleNextLevel = () => {
    const nextLevel = getNextLevel(currentLevelId);
    if (nextLevel) {
      setCurrentLevelId(nextLevel.id);
      initializeLevel(nextLevel.id);
    }
  };

  // Handle level change
  useEffect(() => {
    initializeLevel(currentLevelId);
  }, [currentLevelId, initializeLevel]);

  // Calculate current metrics
  const analysis = simulator.analyzeLattice(lattice);

  // Calculate stars for current attempt
  const stars = isVictory
    ? calculateStars(currentLevel, movesUsed, timeElapsed)
    : 0;

  const canEvolve = !isVictory && movesUsed < currentLevel.maxMoves;
  const hasNextLevel = getNextLevel(currentLevelId) !== undefined;

  return (
    <div className="app">
      {/* Header */}
      <header className="app-header">
        <h1 className="app-title">Seam Weaver</h1>
        <p className="app-subtitle">
          Master phase transitions and critical thresholds through interactive play
        </p>
        <button
          className="btn-tutorial"
          onClick={() => setShowTutorial(true)}
        >
          ? How to Play
        </button>
      </header>

      {/* Main Game Area */}
      <div className="game-container">
        {/* Left Panel: Lattice */}
        <div className="lattice-panel">
          <LatticeCanvas
            lattice={lattice}
            cascadeEvents={cascadeEvents}
            onCellClick={handleCellClick}
            highlightConflicts={true}
            antipodalConstraint={currentLevel.antipodalConstraint}
          />

          {/* Level Selector */}
          <div className="level-selector">
            <label>Level: </label>
            <select
              value={currentLevelId}
              onChange={(e) => setCurrentLevelId(parseInt(e.target.value))}
            >
              {LEVELS.map(level => (
                <option key={level.id} value={level.id}>
                  {level.id}. {level.title}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Right Panel: Controls */}
        <div className="controls-panel">
          <GameControls
            movesLeft={currentLevel.maxMoves - movesUsed}
            maxMoves={currentLevel.maxMoves}
            kstar={kstar}
            temperature={temperature}
            bias={bias}
            coherence={analysis.coherence}
            parityEnergy={analysis.parityEnergy}
            conflicts={analysis.conflicts}
            distanceToSeam={analysis.distanceToSeam}
            levelTitle={currentLevel.title}
            levelDescription={currentLevel.description}
            educationalHint={currentLevel.educationalHint}
            timeLimit={currentLevel.timeLimit}
            timeElapsed={timeElapsed}
            onKstarChange={handleKstarChange}
            onTemperatureChange={handleTemperatureChange}
            onBiasChange={handleBiasChange}
            onEvolve={handleEvolve}
            onReset={handleReset}
            onNextLevel={hasNextLevel && isVictory ? handleNextLevel : undefined}
            isEvolving={isEvolving}
            canEvolve={canEvolve}
          />
        </div>
      </div>

      {/* Overlays */}
      <TutorialOverlay
        isVisible={showTutorial}
        onClose={() => setShowTutorial(false)}
      />

      <VictoryOverlay
        isVisible={isVictory}
        levelTitle={currentLevel.title}
        victoryMessage={currentLevel.victoryMessage}
        stars={stars}
        movesUsed={movesUsed}
        maxMoves={currentLevel.maxMoves}
        timeUsed={timeElapsed}
        kstarUsed={victoryStats.kstarUsed}
        cascadeSize={victoryStats.cascadeSize}
        onNextLevel={hasNextLevel ? handleNextLevel : undefined}
        onReplay={handleReset}
      />

      {/* Footer */}
      <footer className="app-footer">
        <p>
          Learn more about <strong>Antipodal Neural Networks</strong> and{' '}
          <strong>Seam-Lattice Theory</strong> at{' '}
          <a
            href="https://github.com/MacMayo1993/Antipodal-Neural-Net"
            target="_blank"
            rel="noopener noreferrer"
          >
            GitHub
          </a>
        </p>
      </footer>
    </div>
  );
}

export default App;
