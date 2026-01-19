import React from 'react';

interface GameControlsProps {
  // Game state
  movesLeft: number;
  maxMoves: number;
  kstar: number;
  temperature: number;
  bias: number;

  // Metrics
  coherence: number;
  parityEnergy: number;
  conflicts: number;
  distanceToSeam: number;

  // Level info
  levelTitle: string;
  levelDescription: string;
  educationalHint: string;
  timeLimit?: number;
  timeElapsed?: number;

  // Actions
  onKstarChange: (value: number) => void;
  onTemperatureChange: (value: number) => void;
  onBiasChange: (value: number) => void;
  onEvolve: () => void;
  onReset: () => void;
  onNextLevel?: () => void;

  // State
  isEvolving: boolean;
  canEvolve: boolean;
}

export const GameControls: React.FC<GameControlsProps> = ({
  movesLeft,
  maxMoves,
  kstar,
  temperature,
  bias,
  coherence,
  parityEnergy,
  conflicts,
  distanceToSeam,
  levelTitle,
  levelDescription,
  educationalHint,
  timeLimit,
  timeElapsed,
  onKstarChange,
  onTemperatureChange,
  onBiasChange,
  onEvolve,
  onReset,
  onNextLevel,
  isEvolving,
  canEvolve,
}) => {
  // Format time as MM:SS
  const formatTime = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins}:${secs.toString().padStart(2, '0')}`;
  };

  const timeRemaining = timeLimit && timeElapsed !== undefined
    ? Math.max(0, timeLimit - timeElapsed)
    : undefined;

  const isTimeLow = timeRemaining !== undefined && timeRemaining < 10;

  return (
    <div className="game-controls">
      {/* Level Header */}
      <div className="level-header">
        <h2 className="level-title">{levelTitle}</h2>
        <p className="level-description">{levelDescription}</p>
      </div>

      {/* Game Status */}
      <div className="game-status">
        <div className="status-item">
          <span className="status-label">Moves Left:</span>
          <span className={`status-value ${movesLeft === 0 ? 'status-critical' : ''}`}>
            {movesLeft} / {maxMoves}
          </span>
        </div>

        {timeLimit !== undefined && timeRemaining !== undefined && (
          <div className="status-item">
            <span className="status-label">Time:</span>
            <span className={`status-value ${isTimeLow ? 'status-critical' : ''}`}>
              {formatTime(timeRemaining)}
            </span>
          </div>
        )}

        <div className="status-item">
          <span className="status-label">Coherence:</span>
          <span className="status-value">{(coherence * 100).toFixed(1)}%</span>
        </div>
      </div>

      {/* Meters */}
      <div className="meters">
        {/* Parity Energy Meter */}
        <div className="meter">
          <div className="meter-header">
            <span className="meter-label">Parity Energy</span>
            <span className="meter-value">{parityEnergy.toFixed(3)}</span>
          </div>
          <div className="meter-bar">
            <div
              className="meter-fill parity"
              style={{ width: `${parityEnergy * 100}%` }}
            />
            {/* k* marker */}
            <div
              className="kstar-marker"
              style={{ left: `${kstar * 100}%` }}
              title={`k* = ${kstar.toFixed(3)}`}
            />
          </div>
          <div className="meter-hint">
            Lower = closer to coherence | Marker shows k* threshold
          </div>
        </div>

        {/* Distance to Seam */}
        <div className="meter">
          <div className="meter-header">
            <span className="meter-label">Distance to Seam</span>
            <span className="meter-value">{distanceToSeam.toFixed(3)}</span>
          </div>
          <div className="meter-bar">
            <div
              className="meter-fill distance"
              style={{ width: `${Math.min(1, distanceToSeam * 5) * 100}%` }}
            />
          </div>
          <div className="meter-hint">
            Small distance = near critical threshold
          </div>
        </div>

        {/* Conflicts */}
        <div className="meter">
          <div className="meter-header">
            <span className="meter-label">Conflicts</span>
            <span className="meter-value">{conflicts}</span>
          </div>
          <div className="meter-bar">
            <div
              className="meter-fill conflicts"
              style={{ width: `${Math.min(1, conflicts / 20) * 100}%` }}
            />
          </div>
          <div className="meter-hint">
            Cells disagreeing with neighbors
          </div>
        </div>
      </div>

      {/* Control Sliders */}
      <div className="controls">
        <div className="control-group">
          <label className="control-label">
            Critical Threshold (k*): <strong>{kstar.toFixed(3)}</strong>
          </label>
          <input
            type="range"
            min="0.3"
            max="1.0"
            step="0.01"
            value={kstar}
            onChange={(e) => onKstarChange(parseFloat(e.target.value))}
            className="control-slider kstar"
          />
          <div className="control-hint">
            Try ~0.721 for scale-free cascades
          </div>
        </div>

        <div className="control-group">
          <label className="control-label">
            Temperature: <strong>{temperature.toFixed(2)}</strong>
          </label>
          <input
            type="range"
            min="0.01"
            max="0.5"
            step="0.01"
            value={temperature}
            onChange={(e) => onTemperatureChange(parseFloat(e.target.value))}
            className="control-slider temp"
          />
          <div className="control-hint">
            Controls randomness (lower = more deterministic)
          </div>
        </div>

        <div className="control-group">
          <label className="control-label">
            Bias: <strong>{bias.toFixed(2)}</strong>
          </label>
          <input
            type="range"
            min="-1"
            max="1"
            step="0.1"
            value={bias}
            onChange={(e) => onBiasChange(parseFloat(e.target.value))}
            className="control-slider bias"
          />
          <div className="control-hint">
            Negative favors -1 (red), positive favors +1 (blue)
          </div>
        </div>
      </div>

      {/* Action Buttons */}
      <div className="action-buttons">
        <button
          className="btn btn-primary"
          onClick={onEvolve}
          disabled={!canEvolve || isEvolving}
        >
          {isEvolving ? 'Evolving...' : 'Evolve Lattice'}
        </button>

        <button
          className="btn btn-secondary"
          onClick={onReset}
        >
          Reset Level
        </button>

        {onNextLevel && (
          <button
            className="btn btn-success"
            onClick={onNextLevel}
          >
            Next Level →
          </button>
        )}
      </div>

      {/* Educational Hint */}
      <div className="educational-hint">
        <div className="hint-icon">💡</div>
        <div className="hint-text">{educationalHint}</div>
      </div>
    </div>
  );
};
