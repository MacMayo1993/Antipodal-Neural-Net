import React, { useRef, useEffect, useState } from 'react';
import { Lattice } from '../game/Lattice';
import { CascadeEvent } from '../game/LatticeSimulator';

interface LatticeCanvasProps {
  lattice: Lattice;
  cascadeEvents?: CascadeEvent[];
  onCellClick?: (row: number, col: number) => void;
  highlightConflicts?: boolean;
  antipodalConstraint?: boolean;
}

export const LatticeCanvas: React.FC<LatticeCanvasProps> = ({
  lattice,
  cascadeEvents = [],
  onCellClick,
  highlightConflicts = false,
  antipodalConstraint = false,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [hoveredCell, setHoveredCell] = useState<{row: number, col: number} | null>(null);
  const [animationFrame, setAnimationFrame] = useState(0);

  // Canvas dimensions
  const canvasSize = 600;
  const cellSize = canvasSize / lattice.size;

  // Colors
  const COLOR_POSITIVE = '#3b82f6'; // Blue for +1
  const COLOR_NEGATIVE = '#ef4444'; // Red for -1
  const COLOR_CONFLICT = '#fbbf24'; // Yellow outline for conflicts
  const COLOR_HOVER = '#10b981'; // Green for hover
  const COLOR_ANTIPODAL = '#8b5cf6'; // Purple for antipodal pairs

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Clear canvas
    ctx.clearRect(0, 0, canvasSize, canvasSize);

    // Get conflicts if highlighting is enabled
    const conflicts = highlightConflicts ? new Set(
      lattice.getConflictCells().map(c => `${c.row},${c.col}`)
    ) : new Set();

    // Draw cells
    for (let row = 0; row < lattice.size; row++) {
      for (let col = 0; col < lattice.size; col++) {
        const value = lattice.get(row, col);
        const x = col * cellSize;
        const y = row * cellSize;

        // Base color based on cell value
        ctx.fillStyle = value > 0 ? COLOR_POSITIVE : COLOR_NEGATIVE;
        ctx.fillRect(x, y, cellSize, cellSize);

        // Cell border
        ctx.strokeStyle = '#1f2937';
        ctx.lineWidth = 0.5;
        ctx.strokeRect(x, y, cellSize, cellSize);

        // Highlight conflicts
        if (conflicts.has(`${row},${col}`)) {
          ctx.strokeStyle = COLOR_CONFLICT;
          ctx.lineWidth = 2;
          ctx.strokeRect(x + 1, y + 1, cellSize - 2, cellSize - 2);
        }

        // Highlight hovered cell
        if (hoveredCell && hoveredCell.row === row && hoveredCell.col === col) {
          ctx.strokeStyle = COLOR_HOVER;
          ctx.lineWidth = 3;
          ctx.strokeRect(x + 2, y + 2, cellSize - 4, cellSize - 4);

          // Highlight antipodal pair if constraint is active
          if (antipodalConstraint && lattice.size % 2 === 0) {
            const halfSize = lattice.size / 2;
            const antiRow = (row + halfSize) % lattice.size;
            const antiCol = (col + halfSize) % lattice.size;
            const antiX = antiCol * cellSize;
            const antiY = antiRow * cellSize;

            ctx.strokeStyle = COLOR_ANTIPODAL;
            ctx.lineWidth = 3;
            ctx.strokeRect(antiX + 2, antiY + 2, cellSize - 4, cellSize - 4);
          }
        }
      }
    }

    // Draw cascade animations
    if (cascadeEvents.length > 0) {
      cascadeEvents.forEach(event => {
        const x = event.col * cellSize + cellSize / 2;
        const y = event.row * cellSize + cellSize / 2;

        // Pulse effect based on animation frame and generation
        const phase = (animationFrame + event.generation * 5) % 30;
        const radius = (phase / 30) * cellSize * 0.8;
        const opacity = 1 - (phase / 30);

        ctx.beginPath();
        ctx.arc(x, y, radius, 0, 2 * Math.PI);
        ctx.strokeStyle = `rgba(245, 158, 11, ${opacity})`;
        ctx.lineWidth = 2;
        ctx.stroke();
      });
    }

  }, [lattice, hoveredCell, highlightConflicts, antipodalConstraint, cascadeEvents, animationFrame]);

  // Animation loop for cascade effects
  useEffect(() => {
    if (cascadeEvents.length === 0) return;

    const interval = setInterval(() => {
      setAnimationFrame(f => (f + 1) % 30);
    }, 50);

    // Clear after animation completes
    const timeout = setTimeout(() => {
      setAnimationFrame(0);
    }, 1500);

    return () => {
      clearInterval(interval);
      clearTimeout(timeout);
    };
  }, [cascadeEvents]);

  // Handle mouse move for hover effect
  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    const col = Math.floor(x / cellSize);
    const row = Math.floor(y / cellSize);

    if (row >= 0 && row < lattice.size && col >= 0 && col < lattice.size) {
      setHoveredCell({ row, col });
    } else {
      setHoveredCell(null);
    }
  };

  // Handle click
  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!onCellClick) return;

    const canvas = canvasRef.current;
    if (!canvas) return;

    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    const col = Math.floor(x / cellSize);
    const row = Math.floor(y / cellSize);

    if (row >= 0 && row < lattice.size && col >= 0 && col < lattice.size) {
      onCellClick(row, col);
    }
  };

  return (
    <div className="lattice-canvas-container">
      <canvas
        ref={canvasRef}
        width={canvasSize}
        height={canvasSize}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoveredCell(null)}
        onClick={handleClick}
        style={{
          border: '2px solid #374151',
          borderRadius: '8px',
          cursor: onCellClick ? 'pointer' : 'default',
          boxShadow: '0 4px 6px rgba(0, 0, 0, 0.1)',
        }}
      />

      {/* Cell info tooltip */}
      {hoveredCell && (
        <div style={{
          marginTop: '8px',
          padding: '8px 12px',
          backgroundColor: '#1f2937',
          color: '#f3f4f6',
          borderRadius: '4px',
          fontSize: '14px',
          fontFamily: 'monospace',
        }}>
          Cell ({hoveredCell.row}, {hoveredCell.col}): {lattice.get(hoveredCell.row, hoveredCell.col) > 0 ? '+1' : '-1'}
          {antipodalConstraint && lattice.size % 2 === 0 && (
            <>
              {' '}| Antipodal: ({(hoveredCell.row + lattice.size/2) % lattice.size}, {(hoveredCell.col + lattice.size/2) % lattice.size})
            </>
          )}
        </div>
      )}
    </div>
  );
};
