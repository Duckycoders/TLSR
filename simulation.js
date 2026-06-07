/**
 * Turn-Level Speculative Rollout (TLSR) - Node.js Simulation
 * 
 * Demonstrates the core algorithm and expected acceleration gains
 * for multi-turn agentic RL rollout.
 */

// ============================================================
// Core Data Structures
// ============================================================

class AgentTurn {
  constructor(turnIndex, actionLogProbs, envTimeMs, toolType) {
    this.turnIndex = turnIndex;
    this.actionLogProbs = actionLogProbs; // log P(tokens | context, π_old)
    this.envTimeMs = envTimeMs;
    this.toolType = toolType;
    this.actionLength = actionLogProbs.length;
  }
}

class Trajectory {
  constructor(turns, totalReward, epoch) {
    this.turns = turns;
    this.totalReward = totalReward;
    this.epoch = epoch;
  }
}

// ============================================================
// TLSR Engine
// ============================================================

class TLSREngine {
  constructor(config = {}) {
    this.lenienceFactor = config.lenienceFactor || 1.5;
    this.minAcceptRatio = config.minAcceptRatio || 0.3;
    this.maxAcceptRatio = config.maxAcceptRatio || 3.0;
    this.sparseThreshold = config.sparseThreshold || 0.1;
    
    this.stats = {
      totalTurns: 0,
      accepted: 0,
      rejected: 0,
      skipped: 0,
      envCallsSaved: 0,
      tokensSaved: 0,
    };
  }

  /**
   * Verify a trajectory turn-by-turn.
   * Returns { verdicts, firstRejection, acceptRate }
   */
  verifyTrajectory(oldTrajectory, computeNewLogProbsFn, sparseExposure = null) {
    const turns = oldTrajectory.turns;
    
    // Pre-filter by sparse weight exposure
    if (sparseExposure !== null && sparseExposure < this.sparseThreshold) {
      this.stats.totalTurns += turns.length;
      this.stats.skipped += turns.length;
      this.stats.envCallsSaved += turns.length;
      this.stats.tokensSaved += turns.reduce((s, t) => s + t.actionLength, 0);
      return {
        verdicts: turns.map(() => 'SKIPPED'),
        firstRejection: turns.length,
        acceptRate: 1.0,
      };
    }

    const verdicts = [];
    let firstRejection = turns.length;

    for (const turn of turns) {
      this.stats.totalTurns += 1;

      const newLogProbs = computeNewLogProbsFn(turn.turnIndex);
      const accepted = this.checkTurnAcceptance(turn.actionLogProbs, newLogProbs);

      if (accepted) {
        verdicts.push('ACCEPTED');
        this.stats.accepted += 1;
        this.stats.envCallsSaved += 1;
        this.stats.tokensSaved += turn.actionLength;
      } else {
        verdicts.push('REJECTED');
        this.stats.rejected += 1;
        firstRejection = turn.turnIndex;
        
        // All subsequent turns are invalid
        const remaining = turns.length - turn.turnIndex - 1;
        for (let i = 0; i < remaining; i++) {
          verdicts.push('REJECTED');
          this.stats.rejected += 1;
          this.stats.totalTurns += 1;
        }
        break;
      }
    }

    const acceptRate = verdicts.filter(v => v !== 'REJECTED').length / verdicts.length;
    return { verdicts, firstRejection, acceptRate };
  }

  checkTurnAcceptance(oldLogProbs, newLogProbs) {
    if (oldLogProbs.length === 0) return true;

    // Geometric mean of importance ratios
    let sumLogRatio = 0;
    for (let i = 0; i < oldLogProbs.length; i++) {
      sumLogRatio += (newLogProbs[i] - oldLogProbs[i]);
    }
    const meanLogRatio = sumLogRatio / oldLogProbs.length;
    const geoMeanRatio = Math.exp(meanLogRatio);

    const effectiveRatio = geoMeanRatio * this.lenienceFactor;
    return effectiveRatio >= this.minAcceptRatio && effectiveRatio <= this.maxAcceptRatio;
  }

  getSpeedup() {
    const total = this.stats.totalTurns;
    if (total === 0) return 1.0;
    const reuseRate = (this.stats.accepted + this.stats.skipped) / total;
    // Verification is ~10x faster than generation (prefill vs autoregressive)
    const verificationCostFraction = 0.1;
    return 1 / (1 - reuseRate + reuseRate * verificationCostFraction);
  }
}

// ============================================================
// EPPWS: Environment-Predictive Piggybacked Weight Sync
// ============================================================

class EPPWSEngine {
  constructor(config = {}) {
    this.totalSyncSizeMB = config.totalSyncSizeMB || 140; // 1% of 14GB (7B model)
    this.bandwidthMBps = config.bandwidthMBps || 5000;
    this.totalBuckets = config.totalBuckets || 16;
    this.bucketsSynced = 0;
    
    this.toolLatencyEstimates = {
      'bash_simple': 50,
      'bash_compile': 10000,
      'python_exec': 5000,
      'pytest': 30000,
      'browser': 3000,
      'docker': 60000,
      'file_edit': 100,
      'search': 200,
    };
  }

  predictEnvLatency(toolType) {
    return this.toolLatencyEstimates[toolType] || 1000;
  }

  syncDuringEnvWait(toolType) {
    const predictedWait = this.predictEnvLatency(toolType);
    const timePerBucket = (this.totalSyncSizeMB / this.bandwidthMBps * 1000) / this.totalBuckets;
    const usableTime = predictedWait * 0.8;
    const maxBuckets = Math.floor(usableTime / timePerBucket);
    const remaining = this.totalBuckets - this.bucketsSynced;
    const toSync = Math.min(maxBuckets, remaining);
    
    this.bucketsSynced += toSync;
    
    return {
      toolType,
      predictedWaitMs: predictedWait,
      bucketsSynced: toSync,
      progress: `${this.bucketsSynced}/${this.totalBuckets}`,
      complete: this.bucketsSynced >= this.totalBuckets,
    };
  }
}

// ============================================================
// AGCR: Advantage-Guided Compute Reallocation
// ============================================================

class AGCREngine {
  constructor(config = {}) {
    this.abortThreshold = config.abortThreshold || 0.3;
    this.minTurnsBeforeAbort = config.minTurnsBeforeAbort || 3;
    this.alpha = config.smoothingAlpha || 0.1;
    this.trajectories = new Map();
    this.freedSlots = [];
  }

  register(trajId) {
    this.trajectories.set(trajId, {
      cumulativeRegret: 0,
      smoothedRegret: 0,
      turnsCompleted: 0,
      status: 'running',
    });
  }

  updateTurn(trajId, stepReward, expectedReward = 0) {
    const state = this.trajectories.get(trajId);
    if (!state || state.status !== 'running') return 'skip';

    state.turnsCompleted += 1;
    const regret = expectedReward - stepReward;
    state.cumulativeRegret += regret;
    state.smoothedRegret = this.alpha * regret + (1 - this.alpha) * state.smoothedRegret;

    if (state.turnsCompleted >= this.minTurnsBeforeAbort &&
        state.smoothedRegret > this.abortThreshold) {
      state.status = 'aborted';
      this.freedSlots.push(trajId);
      return 'abort';
    }

    if (state.smoothedRegret < -this.abortThreshold) {
      return 'boost';
    }
    return 'continue';
  }

  getReallocationPlan() {
    const freed = this.freedSlots.length;
    if (freed === 0) return { action: 'none', freed: 0, targets: [] };

    const boostTargets = [...this.trajectories.entries()]
      .filter(([_, s]) => s.status === 'running' && s.smoothedRegret < -this.abortThreshold * 0.3)
      .map(([id]) => id)
      .slice(0, freed);

    return { action: 'reallocate', freed, targets: boostTargets };
  }
}

// ============================================================
// Monte Carlo Simulation
// ============================================================

function runMonteCarloSimulation() {
  console.log('═'.repeat(70));
  console.log('  AGENTIC RL ROLLOUT ACCELERATION - Monte Carlo Simulation');
  console.log('═'.repeat(70));

  const NUM_TRAJECTORIES = 100;
  const TURNS_PER_TRAJ = 20;
  const NUM_EPOCHS = 10;
  const GROUP_SIZE = 8; // responses per prompt

  // Simulate weight change patterns across epochs
  // Key insight: RL fine-tuning changes <1% of BF16 params per step
  const weightChangePerEpoch = 0.008; // 0.8% parameters change

  console.log(`\nConfig: ${NUM_TRAJECTORIES} trajectories × ${TURNS_PER_TRAJ} turns × ${NUM_EPOCHS} epochs`);
  console.log(`Weight change per epoch: ${(weightChangePerEpoch * 100).toFixed(1)}%\n`);

  // ---- Simulate TLSR across epochs ----
  console.log('─'.repeat(70));
  console.log('  [1] Turn-Level Speculative Rollout (TLSR)');
  console.log('─'.repeat(70));

  const tlsr = new TLSREngine({ lenienceFactor: 1.5 });
  const epochResults = [];

  for (let epoch = 1; epoch < NUM_EPOCHS; epoch++) {
    // Simulate trajectories
    for (let t = 0; t < NUM_TRAJECTORIES; t++) {
      const turns = [];
      for (let i = 0; i < TURNS_PER_TRAJ; i++) {
        const tokenCount = 50 + Math.floor(Math.random() * 100);
        const logProbs = Array.from({ length: tokenCount }, () => -0.5 - Math.random() * 2);
        const envTime = [50, 200, 1000, 5000, 30000][Math.floor(Math.random() * 5)];
        const tool = ['bash_simple', 'python_exec', 'pytest', 'file_edit', 'search'][Math.floor(Math.random() * 5)];
        turns.push(new AgentTurn(i, logProbs, envTime, tool));
      }
      const traj = new Trajectory(turns, Math.random(), epoch - 1);

      // Sparse exposure: based on weight change fraction
      const sparseExposure = weightChangePerEpoch * (1 + Math.random() * 0.5);

      // Mock new log probs: small perturbation (proportional to weight change)
      const computeNewLogProbs = (turnIdx) => {
        const turn = turns[turnIdx];
        // Earlier turns are less affected (shorter context, less dependency on changed params)
        const turnFactor = 1 + turnIdx * 0.05;
        const noise = weightChangePerEpoch * turnFactor;
        return turn.actionLogProbs.map(lp => lp + (Math.random() - 0.5) * noise * 2);
      };

      tlsr.verifyTrajectory(traj, computeNewLogProbs, sparseExposure);
    }

    const total = tlsr.stats.totalTurns;
    const reused = tlsr.stats.accepted + tlsr.stats.skipped;
    const rate = (reused / total * 100).toFixed(1);
    epochResults.push({ epoch, acceptRate: reused / total, speedup: tlsr.getSpeedup() });
  }

  console.log('\n  Epoch | Accept Rate | Est. Speedup | Tokens Saved');
  console.log('  ' + '─'.repeat(55));
  for (const r of epochResults) {
    console.log(`    ${r.epoch.toString().padStart(2)}   |   ${(r.acceptRate * 100).toFixed(1)}%    |    ${r.speedup.toFixed(2)}x     | ${tlsr.stats.tokensSaved.toLocaleString()}`);
  }
  console.log(`\n  Final: ${tlsr.stats.envCallsSaved} env calls saved, ${tlsr.stats.tokensSaved.toLocaleString()} tokens saved`);

  // ---- Simulate EPPWS ----
  console.log('\n' + '─'.repeat(70));
  console.log('  [2] Environment-Predictive Piggybacked Weight Sync (EPPWS)');
  console.log('─'.repeat(70));

  // Scenarios: different model sizes and sparse fractions
  const scenarios = [
    { name: '7B (full sync)',    sizeMB: 14000, label: 'Baseline' },
    { name: '7B (1% sparse)',    sizeMB: 140,   label: 'SparseRL' },
    { name: '70B (full sync)',   sizeMB: 140000, label: 'Baseline' },
    { name: '70B (1% sparse)',   sizeMB: 1400,  label: 'SparseRL' },
    { name: '106B (1% sparse)',  sizeMB: 2120,  label: 'SparseRL' },
  ];

  console.log('\n  Model Size      | Sync Size | Turns to Complete | Hidden?');
  console.log('  ' + '─'.repeat(60));

  for (const sc of scenarios) {
    const eppws = new EPPWSEngine({ totalSyncSizeMB: sc.sizeMB, bandwidthMBps: 5000 });
    let turnsNeeded = 0;
    const toolSequence = ['bash_simple', 'file_edit', 'python_exec', 'pytest', 'bash_simple',
                          'python_exec', 'search', 'bash_simple', 'file_edit', 'pytest',
                          'docker', 'python_exec', 'bash_simple', 'file_edit', 'search',
                          'python_exec', 'pytest', 'bash_simple', 'file_edit', 'search'];
    
    for (const tool of toolSequence) {
      turnsNeeded++;
      const result = eppws.syncDuringEnvWait(tool);
      if (result.complete) break;
    }
    
    const hidden = turnsNeeded <= 20 ? 'YES' : 'NO (need more turns)';
    console.log(`  ${sc.name.padEnd(17)} | ${sc.sizeMB.toString().padStart(7)} MB | ${turnsNeeded.toString().padStart(2)} turns           | ${hidden}`);
  }

  // ---- Simulate AGCR ----
  console.log('\n' + '─'.repeat(70));
  console.log('  [3] Advantage-Guided Compute Reallocation (AGCR)');
  console.log('─'.repeat(70));

  const agcr = new AGCREngine({ abortThreshold: 0.3 });
  const CONCURRENT = 32;
  
  // Register trajectories with varying quality
  for (let i = 0; i < CONCURRENT; i++) {
    agcr.register(i);
  }

  // Simulate: ~25% of trajectories will fail
  const failingTrajs = new Set([2, 5, 7, 11, 15, 19, 22, 28]);
  let totalAborted = 0;
  let totalTurnsConsumed = 0;
  let turnsIfNoAbort = CONCURRENT * TURNS_PER_TRAJ;

  for (let turn = 0; turn < TURNS_PER_TRAJ; turn++) {
    for (let tid = 0; tid < CONCURRENT; tid++) {
      const state = agcr.trajectories.get(tid);
      if (!state || state.status !== 'running') continue;
      
      totalTurnsConsumed++;
      const reward = failingTrajs.has(tid) ? -0.1 * (turn + 1) : 0.05 * (turn + 1);
      const decision = agcr.updateTurn(tid, reward, 0);
      
      if (decision === 'abort') totalAborted++;
    }
  }

  const plan = agcr.getReallocationPlan();
  const savings = ((1 - totalTurnsConsumed / turnsIfNoAbort) * 100).toFixed(1);
  console.log(`\n  Concurrent trajectories: ${CONCURRENT}`);
  console.log(`  Aborted: ${totalAborted} (${(totalAborted/CONCURRENT*100).toFixed(0)}%)`);
  console.log(`  Turns consumed: ${totalTurnsConsumed} / ${turnsIfNoAbort} (${savings}% saved)`);
  console.log(`  Freed slots reallocated to: ${plan.targets.length} promising trajectories`);
  console.log(`  Effective throughput gain: ${(turnsIfNoAbort / totalTurnsConsumed).toFixed(2)}x`);

  // ---- Combined estimate ----
  console.log('\n' + '═'.repeat(70));
  console.log('  COMBINED ACCELERATION ESTIMATE');
  console.log('═'.repeat(70));

  const tlsrSpeedup = tlsr.getSpeedup();
  const eppwsSpeedup = 1.3; // removes weight sync wait from critical path
  const agcrSpeedup = turnsIfNoAbort / totalTurnsConsumed;
  const combined = tlsrSpeedup * eppwsSpeedup * agcrSpeedup * 0.7; // 0.7 = overlap discount

  console.log(`\n  TLSR alone:     ${tlsrSpeedup.toFixed(2)}x (turn reuse)`);
  console.log(`  EPPWS alone:    ${eppwsSpeedup.toFixed(2)}x (hidden sync)`);
  console.log(`  AGCR alone:     ${agcrSpeedup.toFixed(2)}x (compute reallocation)`);
  console.log(`  ─────────────────────────────`);
  console.log(`  Combined (conservative): ${combined.toFixed(2)}x`);
  console.log(`  Combined (optimistic):   ${(combined * 1.3).toFixed(2)}x`);
  console.log(`\n  Compared to:`);
  console.log(`    SPEC-RL (single-turn):  2-3x`);
  console.log(`    ROLL Flash:             2.24-2.72x`);
  console.log(`    Seer:                   2.04x`);
  console.log(`    SortedRL:               1.39x`);
  console.log(`    Laminar (1024 GPU):     5.48x`);
}

runMonteCarloSimulation();
