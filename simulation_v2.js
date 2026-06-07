/**
 * Turn-Level Speculative Rollout (TLSR) - Realistic Simulation v2
 * 
 * More realistic modeling with:
 * - Actual log-prob divergence increasing with turns
 * - Some trajectories genuinely diverge under new policy
 * - Proper sparse threshold calibration
 */

class TLSREngine {
  constructor(config = {}) {
    this.lenienceFactor = config.lenienceFactor || 1.2;
    this.minAcceptRatio = config.minAcceptRatio || 0.5;
    this.maxAcceptRatio = config.maxAcceptRatio || 2.5;
    this.sparseThreshold = config.sparseThreshold || 0.005; // much stricter
    
    this.stats = { totalTurns: 0, accepted: 0, rejected: 0, skipped: 0,
                   envCallsSaved: 0, tokensSaved: 0, verificationCalls: 0 };
  }

  verifyTrajectory(turns, computeNewLogProbs, sparseExposure) {
    // Pre-filter: only skip if exposure is truly negligible
    if (sparseExposure < this.sparseThreshold) {
      this.stats.totalTurns += turns.length;
      this.stats.skipped += turns.length;
      this.stats.envCallsSaved += turns.length;
      this.stats.tokensSaved += turns.reduce((s, t) => s + t.nTokens, 0);
      return { verdicts: turns.map(() => 'SKIP'), firstReject: turns.length };
    }

    const verdicts = [];
    for (const turn of turns) {
      this.stats.totalTurns += 1;
      this.stats.verificationCalls += 1;

      const { oldLogProbs, newLogProbs } = computeNewLogProbs(turn);
      const accepted = this.checkAcceptance(oldLogProbs, newLogProbs);

      if (accepted) {
        verdicts.push('ACCEPT');
        this.stats.accepted += 1;
        this.stats.envCallsSaved += 1;
        this.stats.tokensSaved += turn.nTokens;
      } else {
        verdicts.push('REJECT');
        this.stats.rejected += 1;
        // Cascade: all after are rejected
        const remaining = turns.length - turn.idx - 1;
        for (let i = 0; i < remaining; i++) {
          verdicts.push('REJECT');
          this.stats.rejected += 1;
          this.stats.totalTurns += 1;
        }
        return { verdicts, firstReject: turn.idx };
      }
    }
    return { verdicts, firstReject: turns.length };
  }

  checkAcceptance(oldLP, newLP) {
    let sumLogRatio = 0;
    for (let i = 0; i < oldLP.length; i++) {
      sumLogRatio += (newLP[i] - oldLP[i]);
    }
    const meanLogRatio = sumLogRatio / oldLP.length;
    const ratio = Math.exp(meanLogRatio) * this.lenienceFactor;
    return ratio >= this.minAcceptRatio && ratio <= this.maxAcceptRatio;
  }

  getMetrics() {
    const total = this.stats.totalTurns;
    const reused = this.stats.accepted + this.stats.skipped;
    const verifyFraction = 0.1; // verification ≈ 10% cost of generation
    const effectiveRate = reused / Math.max(total, 1);
    const speedup = 1 / (1 - effectiveRate + effectiveRate * verifyFraction);
    return { total, reused, effectiveRate, speedup, ...this.stats };
  }
}

// ============================================================
// Realistic Log-Prob Divergence Model
// ============================================================

function modelLogProbDivergence(turnIdx, nTokens, weightChangeFraction, epoch) {
  /**
   * Models how much log-probs diverge between π_old and π_new.
   * 
   * Key factors:
   * 1. Later turns diverge more (context drift accumulates)
   * 2. More weight change → more divergence
   * 3. Tokens at high-entropy positions diverge more
   * 4. Some trajectories hit "policy switch points" where behavior flips
   */
  
  const oldLogProbs = [];
  const newLogProbs = [];

  for (let i = 0; i < nTokens; i++) {
    // Base log prob (typical LLM token)
    const baseLp = -0.3 - Math.random() * 2.5; // range [-0.3, -2.8]
    oldLogProbs.push(baseLp);

    // Divergence increases with:
    // - turn index (context drift)
    // - weight change fraction
    // - token entropy (higher base_lp = lower entropy = less divergence)
    const turnFactor = 1 + turnIdx * 0.15; // 15% more divergence per turn
    const entropyFactor = Math.max(0.5, -baseLp / 2); // high entropy = more sensitive
    const epochDecay = 1 + epoch * 0.1; // policies diverge more in later epochs

    const stddev = weightChangeFraction * turnFactor * entropyFactor * epochDecay * 5;
    const noise = randomNormal() * stddev;
    
    newLogProbs.push(baseLp + noise);
  }

  return { oldLogProbs, newLogProbs };
}

function randomNormal() {
  // Box-Muller
  const u1 = Math.random();
  const u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// ============================================================
// Main Simulation
// ============================================================

function runSimulation() {
  console.log('═'.repeat(70));
  console.log('  TLSR REALISTIC SIMULATION v2');
  console.log('═'.repeat(70));

  const configs = [
    { name: 'Conservative (ℓ=1.0)', lenienceFactor: 1.0, sparseThreshold: 0.003 },
    { name: 'Moderate (ℓ=1.2)',     lenienceFactor: 1.2, sparseThreshold: 0.005 },
    { name: 'Aggressive (ℓ=1.5)',   lenienceFactor: 1.5, sparseThreshold: 0.008 },
    { name: 'Very Aggr (ℓ=2.0)',    lenienceFactor: 2.0, sparseThreshold: 0.01 },
  ];

  const TRAJS = 200;
  const TURNS = 15;
  const weightChanges = [0.005, 0.008, 0.01, 0.015, 0.02]; // 0.5% to 2%

  console.log(`\nSimulating ${TRAJS} trajectories × ${TURNS} turns`);
  console.log(`Testing across weight change fractions: ${weightChanges.map(w => `${(w*100).toFixed(1)}%`).join(', ')}\n`);

  // Table header
  console.log('  Weight Δ  | Config              | Accept % | Skip % | Speedup | Verify Calls');
  console.log('  ' + '─'.repeat(75));

  for (const wc of weightChanges) {
    for (const cfg of configs) {
      const tlsr = new TLSREngine(cfg);

      for (let t = 0; t < TRAJS; t++) {
        const turns = [];
        for (let i = 0; i < TURNS; i++) {
          const nTokens = 30 + Math.floor(Math.random() * 120);
          turns.push({ idx: i, nTokens });
        }

        // Sparse exposure: correlates with weight change but has variance
        const sparseExposure = wc * (0.5 + Math.random() * 1.5);

        const computeNewLogProbs = (turn) => {
          return modelLogProbDivergence(turn.idx, turn.nTokens, wc, 3);
        };

        tlsr.verifyTrajectory(turns, computeNewLogProbs, sparseExposure);
      }

      const m = tlsr.getMetrics();
      const acceptPct = (m.accepted / Math.max(m.total, 1) * 100).toFixed(1);
      const skipPct = (m.skipped / Math.max(m.total, 1) * 100).toFixed(1);
      console.log(
        `  ${(wc*100).toFixed(1)}%     | ${cfg.name.padEnd(20)}| ${acceptPct.padStart(6)}% | ${skipPct.padStart(5)}% | ${m.speedup.toFixed(2).padStart(6)}x | ${m.verificationCalls}`
      );
    }
    console.log('  ' + '─'.repeat(75));
  }

  // ============================================================
  // Comparison with SPEC-RL (single-turn)
  // ============================================================
  console.log('\n' + '═'.repeat(70));
  console.log('  COMPARISON: TLSR vs SPEC-RL');
  console.log('═'.repeat(70));

  console.log(`
  SPEC-RL (token-level, single-turn):
  - Accepts individual tokens sequentially
  - First rejection → generate rest from scratch
  - Reported: 2-3x speedup (max 2.88x)
  - Does NOT save environment calls
  
  TLSR (turn-level, multi-turn):
  - Accepts entire turns (= hundreds of tokens)
  - Verification: 1 prefill pass per turn vs N decode steps
  - Each accepted turn saves: generation time + environment call time
  - Environment calls can take 100ms-60s each
  
  Key advantage of TLSR for agentic RL:
  ┌─────────────────────────────────────────────────────────────┐
  │ For a 15-turn trajectory with 80% accept rate:              │
  │                                                             │
  │ Time saved per trajectory:                                  │
  │   12 turns × (avg 80 tokens × decode_time + env_wait)      │
  │   = 12 × (80 × 10ms + 2000ms)  [assuming 10ms/token, 2s env]│
  │   = 12 × (800ms + 2000ms) = 33,600ms saved                 │
  │                                                             │
  │ Verification cost:                                          │
  │   15 turns × prefill_time(80 tokens)                        │
  │   = 15 × 50ms = 750ms                                      │
  │                                                             │
  │ Net savings: 33,600 - 750 = 32,850ms per trajectory         │
  │ Speedup: ~12x for generation phase                          │
  │                                                             │
  │ Even with conservative 60% accept rate:                     │
  │   9 × 2800ms - 15 × 50ms = 24,450ms → ~6x speedup         │
  └─────────────────────────────────────────────────────────────┘
  `);

  // ============================================================
  // EPPWS: When does env-wait cover sync?
  // ============================================================
  console.log('═'.repeat(70));
  console.log('  EPPWS: Environment Wait Budget Analysis');
  console.log('═'.repeat(70));

  // Typical agentic trajectory tool-use distribution
  const toolDistribution = {
    'bash_simple': { prob: 0.25, avgMs: 50 },
    'file_edit': { prob: 0.20, avgMs: 100 },
    'python_exec': { prob: 0.15, avgMs: 5000 },
    'search': { prob: 0.15, avgMs: 200 },
    'browser': { prob: 0.10, avgMs: 3000 },
    'pytest': { prob: 0.08, avgMs: 30000 },
    'bash_compile': { prob: 0.05, avgMs: 10000 },
    'docker': { prob: 0.02, avgMs: 60000 },
  };

  // Expected env wait per trajectory
  let expectedWaitPerTurn = 0;
  for (const [tool, info] of Object.entries(toolDistribution)) {
    expectedWaitPerTurn += info.prob * info.avgMs;
  }
  const expectedWaitPerTraj = expectedWaitPerTurn * TURNS;

  console.log(`\n  Expected env wait per turn: ${expectedWaitPerTurn.toFixed(0)}ms`);
  console.log(`  Expected env wait per trajectory (${TURNS} turns): ${(expectedWaitPerTraj/1000).toFixed(1)}s`);
  console.log(`\n  Can we hide weight sync in this budget?`);
  console.log('  ' + '─'.repeat(55));

  const modelSizes = [
    { name: '7B',   fullMB: 14000,  sparseMB: 140 },
    { name: '14B',  fullMB: 28000,  sparseMB: 280 },
    { name: '32B',  fullMB: 64000,  sparseMB: 640 },
    { name: '70B',  fullMB: 140000, sparseMB: 1400 },
    { name: '106B', fullMB: 212000, sparseMB: 2120 },
  ];

  const bandwidth = 5000; // MB/s (typical NVLink/IB)

  console.log('  Model | Full Sync Time | Sparse Sync Time | Env Budget | Hidden?');
  console.log('  ' + '─'.repeat(65));
  
  for (const model of modelSizes) {
    const fullSync = (model.fullMB / bandwidth * 1000);
    const sparseSync = (model.sparseMB / bandwidth * 1000);
    const hidden = sparseSync < expectedWaitPerTraj;
    console.log(
      `  ${model.name.padEnd(5)} | ${(fullSync/1000).toFixed(1).padStart(7)}s       | ${(sparseSync/1000).toFixed(2).padStart(7)}s          | ${(expectedWaitPerTraj/1000).toFixed(1).padStart(5)}s     | ${hidden ? 'YES' : 'NO (need ' + ((sparseSync - expectedWaitPerTraj)/1000).toFixed(1) + 's more)'}`
    );
  }

  // ============================================================
  // Novel Insight: Interaction between TLSR and EPPWS
  // ============================================================
  console.log('\n' + '═'.repeat(70));
  console.log('  KEY INSIGHT: TLSR + EPPWS Synergy');
  console.log('═'.repeat(70));

  console.log(`
  Critical observation: TLSR and EPPWS create a virtuous cycle!
  
  1. TLSR accepts early turns → those turns still have env waits
  2. Accepted turns' env waits are "free time" → use for weight sync
  3. Once sync completes during accepted turns, the rejected turns
     (which need re-generation) already have the new weights loaded!
  
  Timeline comparison:
  
  Traditional:
  [Gen T1][Env1][Gen T2][Env2]...[Train][Sync 2s][Gen T1'][Env1']...
                                         ^^^^^^^^
                                         Visible stall!
  
  TLSR only:
  [Verify T1-12: 750ms][Gen T13-15 from scratch: 8.4s]...[Train][Sync 2s]
                                                                  ^^^^^^^^
                                                                  Still visible!
  
  TLSR + EPPWS:
  [Verify T1][Env1: sync bucket 1-2][Verify T2][Env2: sync bucket 3-4]...
  [Verify T12][Env12: sync COMPLETE!][Gen T13-15: already has new weights]
  → ZERO visible sync stall!
  
  The env waits during accepted/verified turns absorb the weight sync.
  Since accepted turns still trigger their original environment calls
  (for trajectory fidelity checking), this time is truly "free."
  `);

  // ============================================================
  // What's actually novel (gap analysis)
  // ============================================================
  console.log('═'.repeat(70));
  console.log('  GAP ANALYSIS: What Nobody Has Done');
  console.log('═'.repeat(70));

  console.log(`
  ┌────────────────────────────────────────────────────────────────────┐
  │ Technique                    │ Existing Work      │ Our Extension  │
  ├────────────────────────────────────────────────────────────────────┤
  │ Speculative token reuse      │ SPEC-RL (token)    │ TLSR (turn)    │
  │ Environment determinism      │ nobody exploits    │ free env skip  │
  │ Sparse weight → verification │ SparseRL (sync)    │ verification   │
  │   skip                       │                    │   skip signal  │
  │ Env-wait → useful compute    │ nobody             │ EPPWS          │
  │ Abort + reallocate           │ ESPO (abort only)  │ AGCR (+ reuse) │
  │ TLSR × EPPWS synergy         │ nobody             │ virtuous cycle │
  │ Turn-level geometric IS      │ StepPO (training)  │ for acceptance │
  │   ratio                      │                    │   criterion    │
  │ Prefix reuse × speculative   │ both exist solo    │ combined       │
  │   rollout                    │                    │   (schedule-   │
  │                              │                    │   level + TLSR)│
  └────────────────────────────────────────────────────────────────────┘
  
  Strongest novelty claim: TLSR (turn-level speculative rollout)
  - SPEC-RL is token-level for single-turn → we are turn-level for multi-turn
  - The "environment determinism" insight is completely new
  - No prior work combines speculative verification with env-call savings
  
  Second strongest: EPPWS (env-wait as sync window)
  - Nobody has connected "agent waits for tool" with "weight transfer"
  - It's obvious in retrospect but not in any paper
  
  Actionable contribution path:
  1. Write TLSR paper (most novel, highest impact for agentic RL)
  2. Implement in SGLang RL API (practical contribution)
  3. EPPWS can be a section in the same paper or a workshop paper
  `);
}

runSimulation();
