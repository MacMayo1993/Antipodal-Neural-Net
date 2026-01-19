import React, { useEffect, useState } from 'react';

interface VictoryOverlayProps {
  isVisible: boolean;
  levelTitle: string;
  victoryMessage: string;
  stars: number;
  movesUsed: number;
  maxMoves: number;
  timeUsed?: number;
  kstarUsed: number;
  cascadeSize: number;
  onNextLevel?: () => void;
  onReplay: () => void;
}

export const VictoryOverlay: React.FC<VictoryOverlayProps> = ({
  isVisible,
  levelTitle,
  victoryMessage,
  stars,
  movesUsed,
  maxMoves,
  timeUsed,
  kstarUsed,
  cascadeSize,
  onNextLevel,
  onReplay,
}) => {
  const [showConfetti, setShowConfetti] = useState(false);

  useEffect(() => {
    if (isVisible) {
      setShowConfetti(true);
      const timer = setTimeout(() => setShowConfetti(false), 3000);
      return () => clearTimeout(timer);
    }
  }, [isVisible]);

  if (!isVisible) return null;

  const formatTime = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins}:${secs.toString().padStart(2, '0')}`;
  };

  return (
    <div className="victory-overlay">
      <div className="victory-content">
        {/* Confetti animation */}
        {showConfetti && (
          <div className="confetti">
            {Array.from({ length: 50 }).map((_, i) => (
              <div
                key={i}
                className="confetti-piece"
                style={{
                  left: `${Math.random() * 100}%`,
                  animationDelay: `${Math.random() * 2}s`,
                  backgroundColor: ['#3b82f6', '#ef4444', '#fbbf24', '#10b981', '#8b5cf6'][Math.floor(Math.random() * 5)],
                }}
              />
            ))}
          </div>
        )}

        {/* Victory Header */}
        <div className="victory-header">
          <h1 className="victory-title">SEAM CROSSED!</h1>
          <h2 className="victory-subtitle">{levelTitle}</h2>
        </div>

        {/* Stars */}
        <div className="stars">
          {Array.from({ length: 3 }).map((_, i) => (
            <span
              key={i}
              className={`star ${i < stars ? 'star-filled' : 'star-empty'}`}
            >
              ★
            </span>
          ))}
        </div>

        {/* Victory Message */}
        <div className="victory-message">
          <p>{victoryMessage}</p>
        </div>

        {/* Stats */}
        <div className="victory-stats">
          <div className="stat">
            <span className="stat-label">Moves Used:</span>
            <span className="stat-value">{movesUsed} / {maxMoves}</span>
          </div>

          {timeUsed !== undefined && (
            <div className="stat">
              <span className="stat-label">Time:</span>
              <span className="stat-value">{formatTime(timeUsed)}</span>
            </div>
          )}

          <div className="stat">
            <span className="stat-label">k* Used:</span>
            <span className="stat-value">{kstarUsed.toFixed(3)}</span>
            {Math.abs(kstarUsed - 0.721) < 0.05 && (
              <span className="stat-bonus">Perfect!</span>
            )}
          </div>

          <div className="stat">
            <span className="stat-label">Total Cascade Size:</span>
            <span className="stat-value">{cascadeSize} cells</span>
          </div>
        </div>

        {/* Understanding Achieved */}
        <div className="understanding-box">
          <div className="understanding-icon">✨</div>
          <div className="understanding-text">
            <strong>Understanding Achieved!</strong>
            <p>
              Mutual information maximized at k* ≈ {kstarUsed.toFixed(3)}.
              This represents the MDL-optimal point where forward and backward
              models perfectly balance—an irreversible coherence transition.
            </p>
          </div>
        </div>

        {/* Action Buttons */}
        <div className="victory-actions">
          <button
            className="btn btn-secondary"
            onClick={onReplay}
          >
            ↻ Replay Level
          </button>

          {onNextLevel && (
            <button
              className="btn btn-primary"
              onClick={onNextLevel}
            >
              Next Challenge →
            </button>
          )}
        </div>

        {/* Educational Footer */}
        <div className="victory-footer">
          <p className="footer-text">
            This intuition translates directly to neural regime-switching models,
            where seam-gating enables smooth transitions between antipodal dynamics.
          </p>
        </div>
      </div>
    </div>
  );
};
