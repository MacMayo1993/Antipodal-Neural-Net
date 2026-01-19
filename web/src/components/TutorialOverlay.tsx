import React, { useState } from 'react';

interface TutorialOverlayProps {
  isVisible: boolean;
  onClose: () => void;
}

export const TutorialOverlay: React.FC<TutorialOverlayProps> = ({
  isVisible,
  onClose,
}) => {
  const [page, setPage] = useState(0);

  if (!isVisible) return null;

  const pages = [
    {
      title: "Welcome to Seam Weaver!",
      content: (
        <>
          <p>
            You are a <strong>seam weaver</strong>, tasked with resolving conflicts
            in a toroidal belief lattice. Your goal: achieve <strong>global coherence</strong>
            (all cells in the same state) with minimal interventions.
          </p>
          <p>
            Each cell can be in state <span style={{color: '#3b82f6'}}>+1 (blue)</span> or{' '}
            <span style={{color: '#ef4444'}}>-1 (red)</span>. When cells disagree with
            their neighbors, conflicts arise.
          </p>
        </>
      ),
    },
    {
      title: "The Critical Threshold",
      content: (
        <>
          <p>
            The lattice evolves according to a <strong>critical threshold k*</strong>.
          </p>
          <ul>
            <li>
              <strong>Below k* ≈ 0.721</strong>: <em>Subcritical regime</em> - cascades die
              out quickly. Local fixes don't spread globally.
            </li>
            <li>
              <strong>At k* ≈ 0.721</strong>: <em>Critical regime</em> - beautiful scale-free
              cascades. Maximum information transfer.
            </li>
            <li>
              <strong>Above k* ≈ 0.721</strong>: <em>Supercritical regime</em> - explosive
              cascades that may overshoot.
            </li>
          </ul>
          <p>
            Your task: find the sweet spot where cascades are powerful yet controlled.
          </p>
        </>
      ),
    },
    {
      title: "How to Play",
      content: (
        <>
          <ol>
            <li>
              <strong>Click cells</strong> to flip them (+1 ↔ -1). This counts as a "move".
            </li>
            <li>
              <strong>Adjust k*</strong> using the slider to control cascade behavior.
            </li>
            <li>
              <strong>Click "Evolve Lattice"</strong> to trigger a cascade step. Watch
              conflicts propagate!
            </li>
            <li>
              <strong>Achieve 100% coherence</strong> before running out of moves.
            </li>
          </ol>
          <p>
            <em>Pro tip:</em> You don't need to fix everything manually. Let the
            critical dynamics do the heavy lifting!
          </p>
        </>
      ),
    },
    {
      title: "Key Concepts",
      content: (
        <>
          <p><strong>Parity Energy:</strong> Measures distance from coherence. High = far from seam, Low = near resolution.</p>

          <p><strong>Distance to Seam:</strong> How far your current parity is from k*. Small distance = optimal for cascades.</p>

          <p><strong>Coherence:</strong> Agreement level (0-100%). Victory at 100%!</p>

          <p><strong>Bias:</strong> Preference for +1 or -1. Use this to guide the lattice toward a specific state.</p>

          <p><strong>Temperature:</strong> Controls randomness. Lower = more deterministic cascades.</p>
        </>
      ),
    },
    {
      title: "The Science Behind It",
      content: (
        <>
          <p>
            This game teaches real concepts from <strong>phase transitions</strong> and{' '}
            <strong>neural regime-switching</strong>:
          </p>
          <ul>
            <li>
              <strong>Seam-lattices</strong> model how neural networks transition between
              antipodal states (think bullish ↔ bearish market regimes).
            </li>
            <li>
              <strong>k* ≈ 0.721</strong> is the theoretical phase boundary where systems
              exhibit critical behavior.
            </li>
            <li>
              <strong>Parity energy</strong> corresponds to Z₂ symmetry in physics - the
              balance between even/odd states.
            </li>
            <li>
              The <strong>"aha moment"</strong> when you cross the seam mirrors irreversible
              understanding in learning systems.
            </li>
          </ul>
          <p>
            <em>Ready to become a Seam Master?</em>
          </p>
        </>
      ),
    },
  ];

  const currentPage = pages[page];

  return (
    <div className="tutorial-overlay">
      <div className="tutorial-content">
        <h2 className="tutorial-title">{currentPage.title}</h2>

        <div className="tutorial-body">
          {currentPage.content}
        </div>

        <div className="tutorial-nav">
          <button
            className="btn btn-secondary"
            onClick={() => setPage(Math.max(0, page - 1))}
            disabled={page === 0}
          >
            ← Previous
          </button>

          <div className="tutorial-dots">
            {pages.map((_, i) => (
              <span
                key={i}
                className={`dot ${i === page ? 'dot-active' : ''}`}
                onClick={() => setPage(i)}
              />
            ))}
          </div>

          {page < pages.length - 1 ? (
            <button
              className="btn btn-primary"
              onClick={() => setPage(page + 1)}
            >
              Next →
            </button>
          ) : (
            <button
              className="btn btn-success"
              onClick={onClose}
            >
              Start Playing!
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
