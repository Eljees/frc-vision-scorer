// Offline scenario rows come from a dated simulation. Changing the pace only
// changes which plans qualify. Video publication times stay fixed.
const HOSTS = {
  RP1: 'Runpod L40S', RP2: 'Runpod dual L40S',
  V50: 'Vast.ai RTX 5090', VQ: 'Vast.ai RTX 5090 (quote)',
  VL: 'Vast.ai L40S', V30: 'Vast.ai RTX 3090', V4: 'Vast.ai L4',
};

export function fleetName(id) {
  return id.split('+').map(part => {
    const [n, key] = part.split('x');
    return n + ' × ' + HOSTS[key];
  }).join(' + ');
}

export function comparePlans(plans, { goal, pool, cap, factor, pace }) {
  const live = goal !== 'cost' && goal !== 'speed';
  const deadline = { hour: 3600, half: 1800 }[goal];
  const limit = !live && cap === 16 ? 16 : Math.min(4, cap);
  const rows = [];
  for (const plan of plans) {
    if (live !== !!plan.lag || plan.gpus > limit || plan.factor !== factor) continue;
    const keys = plan.id.split('+').map(part => part.split('x')[1]);
    if (pool === 'runpod' && !keys.every(k => k.startsWith('RP'))) continue;
    if (pool === 'tested' && !keys.every(k => ['V50', 'RP1', 'RP2'].includes(k))) continue;
    const reason = live && plan.capacity < 3600 / pace ? 'Below pace'
      : deadline && plan.peak > deadline ? 'Over deadline' : '';
    rows.push({ ...plan, reason });
  }
  rows.sort((a, b) => Number(!!a.reason) - Number(!!b.reason)
    // When no plan qualifies, show a setup that can sustain the pace first,
    // then the smallest peak wait, rather than the least expensive failure.
    || (a.reason && b.reason ? Number(a.reason === 'Below pace') - Number(b.reason === 'Below pace') || a.peak - b.peak : 0)
    || (goal === 'speed' ? a.elapsed - b.elapsed : 0)
    || (goal === 'instant' ? a.peak - b.peak || a.median - b.median : 0)
    || a.cost - b.cost || a.gpus - b.gpus);
  return { live, deadline, rows, best: rows.find(r => !r.reason) };
}
