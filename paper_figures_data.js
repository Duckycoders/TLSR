/**
 * Generate data for paper figures.
 * Produces CSV/JSON that can be imported into matplotlib/tikz for final paper.
 */

// ============================================================
// Figure 1: Timeline comparison (Standard vs TLSR)
// ============================================================

function generateTimelineData() {
  console.log('=== Figure 1: Timeline Comparison ===\n');
  
  const turns = 15;
  const genTime = 800;  // ms per turn generation
  const envTime = 150;  // ms per turn env execution
  const verifyTime = 5; // ms per turn verification
  const acceptedTurns = 9; // 60% acceptance
  
  // Standard pipeline
  const standardTimeline = [];
  let t = 0;
  for (let i = 0; i < turns; i++) {
    standardTimeline.push({turn: i, start: t, end: t + genTime, type: 'generation'});
    t += genTime;
    standardTimeline.push({turn: i, start: t, end: t + envTime, type: 'environment'});
    t += envTime;
  }
  const standardTotal = t;
  
  // TLSR pipeline
  const tlsrTimeline = [];
  t = 0;
  for (let i = 0; i < acceptedTurns; i++) {
    tlsrTimeline.push({turn: i, start: t, end: t + verifyTime, type: 'verify'});
    t += verifyTime;
    // Skip both gen and env for deterministic accepted turns
  }
  for (let i = acceptedTurns; i < turns; i++) {
    tlsrTimeline.push({turn: i, start: t, end: t + genTime, type: 'generation'});
    t += genTime;
    tlsrTimeline.push({turn: i, start: t, end: t + envTime, type: 'environment'});
    t += envTime;
  }
  const tlsrTotal = t;
  
  console.log(`Standard: ${standardTotal}ms (${(standardTotal/1000).toFixed(1)}s)`);
  console.log(`TLSR:     ${tlsrTotal}ms (${(tlsrTotal/1000).toFixed(1)}s)`);
  console.log(`Speedup:  ${(standardTotal/tlsrTotal).toFixed(2)}x\n`);
  
  // Output as JSON for plotting
  console.log('Standard timeline (first 5 events):');
  standardTimeline.slice(0, 10).forEach(e => 
    console.log(`  Turn ${e.turn}: ${e.type.padEnd(12)} [${e.start}-${e.end}ms]`)
  );
  console.log('  ...');
  console.log(`\nTLSR timeline:`);
  tlsrTimeline.forEach(e => 
    console.log(`  Turn ${e.turn}: ${e.type.padEnd(12)} [${e.start}-${e.end}ms]`)
  );
}

// ============================================================
// Figure 2: Acceptance rate vs epoch (prediction)
// ============================================================

function generateAcceptanceData() {
  console.log('\n=== Figure 2: Acceptance Rate vs Epoch ===\n');
  
  // Based on entropy simulation + SPEC-RL empirical data
  const epochs = 30;
  const scenarios = [
    {name: 'KL=0.02 (low)', klBase: 0.02},
    {name: 'KL=0.03 (typical)', klBase: 0.03},
    {name: 'KL=0.05 (high)', klBase: 0.05},
  ];
  
  console.log('Epoch,' + scenarios.map(s => s.name).join(','));
  
  for (let epoch = 1; epoch <= epochs; epoch++) {
    const values = scenarios.map(s => {
      // KL decreases with training (entropy collapse)
      const effectiveKL = s.klBase * Math.exp(-0.02 * epoch);
      // Switch probability also decreases
      const switchProb = 0.08 * Math.exp(-0.05 * epoch);
      // Turn acceptance
      const perTurnAccept = (1 - switchProb) * Math.min(1, 1 / (1 + effectiveKL * 5));
      // Cascade for 15 turns
      let cascade = 1;
      let expectedAccepted = 0;
      for (let i = 0; i < 15; i++) {
        cascade *= perTurnAccept * (1 - 0.02 * i); // drift factor
        expectedAccepted += cascade;
      }
      return (expectedAccepted / 15 * 100).toFixed(1);
    });
    console.log(`${epoch},${values.join(',')}`);
  }
}

// ============================================================
// Figure 3: Speedup breakdown by component
// ============================================================

function generateSpeedupBreakdown() {
  console.log('\n=== Figure 3: Speedup Breakdown ===\n');
  
  const configs = [
    {name: 'Baseline', genSave: 0, envSave: 0, overlapSave: 0},
    {name: 'TLSR (gen only)', genSave: 0.6, envSave: 0, overlapSave: 0},
    {name: 'TLSR (gen+env)', genSave: 0.6, envSave: 0.6*0.85, overlapSave: 0},
    {name: 'TLSR+EPPWS', genSave: 0.6, envSave: 0.6*0.85, overlapSave: 0.3},
    {name: 'TLSR+POPO+EPPWS', genSave: 0.6*0.3+0.7, envSave: 0.6*0.85*0.3+0.7, overlapSave: 0.3},
  ];
  
  const baseTime = 15 * (800 + 150); // 14250ms
  
  console.log('Config,Time(ms),Speedup');
  for (const c of configs) {
    const genTime = (1 - c.genSave) * 15 * 800;
    const envTime = (1 - c.envSave) * 15 * 150;
    const verifyTime = 15 * 5; // always pay verification
    const totalTime = (genTime + envTime + verifyTime) * (1 - c.overlapSave);
    const speedup = baseTime / totalTime;
    console.log(`${c.name},${totalTime.toFixed(0)},${speedup.toFixed(2)}`);
  }
}

// ============================================================
// Figure 4: Advantage collapse rate
// ============================================================

function generateCollapseData() {
  console.log('\n=== Figure 4: Advantage Collapse Rate ===\n');
  
  console.log('Epoch,Standard_RL,TLSR_30,TLSR_50,TLSR_70,DyJR');
  
  const decayRate = 0.08;
  let H_std = 2.5, H_30 = 2.5, H_50 = 2.5, H_70 = 2.5, H_dyjr = 2.5;
  
  for (let epoch = 0; epoch <= 25; epoch++) {
    // Collapse probability
    const pCollapse = (H) => 1 / (1 + Math.exp((H - 1.5) * 3));
    
    console.log(`${epoch},${(pCollapse(H_std)*100).toFixed(1)},${(pCollapse(H_30)*100).toFixed(1)},${(pCollapse(H_50)*100).toFixed(1)},${(pCollapse(H_70)*100).toFixed(1)},${(pCollapse(H_dyjr)*100).toFixed(1)}`);
    
    // Update entropies
    const decay = (H) => decayRate * (1 + 1.0 / Math.max(H, 0.5));
    
    H_std = Math.max(0.1, H_std - decay(H_std));
    
    const oldH_30 = H_30;
    H_30 = Math.max(0.1, (0.3 * oldH_30 + 0.7 * H_30) - decay(0.3 * oldH_30 + 0.7 * H_30));
    
    const oldH_50 = H_50;
    H_50 = Math.max(0.1, (0.5 * oldH_50 + 0.5 * H_50) - decay(0.5 * oldH_50 + 0.5 * H_50));
    
    const oldH_70 = H_70;
    H_70 = Math.max(0.1, (0.7 * oldH_70 + 0.3 * H_70) - decay(0.7 * oldH_70 + 0.3 * H_70));
    
    H_dyjr = Math.max(0.1, H_dyjr - decay(H_dyjr) * 0.5);
  }
}

// ============================================================
// Table: Comparison with prior art
// ============================================================

function generateComparisonTable() {
  console.log('\n=== Table 1: Comparison with Prior Art ===\n');
  
  const methods = [
    {name: 'SPEC-RL', granularity: 'Token', multiTurn: 'No', envSkip: 'No', diversity: 'No', speedup: '2.88x', theory: 'Approx'},
    {name: 'ROLL Flash', granularity: 'Pipeline', multiTurn: 'Yes', envSkip: 'No', diversity: 'No', speedup: '2.72x', theory: 'No'},
    {name: 'Seer', granularity: 'Request', multiTurn: 'No', envSkip: 'No', diversity: 'No', speedup: '2.04x', theory: 'No'},
    {name: 'POPO', granularity: 'Prompt', multiTurn: 'No', envSkip: 'No', diversity: 'Partial', speedup: '3.3x*', theory: 'No'},
    {name: 'DyJR', granularity: 'Trajectory', multiTurn: 'No', envSkip: 'No', diversity: 'Yes', speedup: '1.0x', theory: 'Yes'},
    {name: 'Exp.Replay', granularity: 'Trajectory', multiTurn: 'Yes', envSkip: 'No', diversity: 'Partial', speedup: '1.7x', theory: 'No'},
    {name: 'TLSR (ours)', granularity: 'Turn', multiTurn: 'Yes', envSkip: 'Yes', diversity: 'Yes', speedup: '2.5x+', theory: 'Yes'},
  ];
  
  console.log('Method       | Granularity | Multi-Turn | Env Skip | Diversity | Speedup | Theory');
  console.log('─'.repeat(85));
  methods.forEach(m => {
    console.log(`${m.name.padEnd(13)}| ${m.granularity.padEnd(12)}| ${m.multiTurn.padEnd(11)}| ${m.envSkip.padEnd(9)}| ${m.diversity.padEnd(10)}| ${m.speedup.padEnd(8)}| ${m.theory}`);
  });
  console.log('\n* POPO speedup is in "effective training steps", not wall-clock rollout');
}

// Run all
generateTimelineData();
generateAcceptanceData();
generateSpeedupBreakdown();
generateCollapseData();
generateComparisonTable();
