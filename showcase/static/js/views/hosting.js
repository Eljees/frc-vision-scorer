import { h, num } from '../ui.js';
import { comparePlans, fleetName } from '../hosting.js';

const base = '/static/hosting/';
const money = n => '$' + num(Number(n), 2);
const link = (href, text) => h('a', { href }, text);
const download = (file, label) => h('a.more', { href: base + file, download: file }, label);
const note = (...text) => h('p.host-note', ...text);
const heading = (id, title, ...children) => h('section.host-section#' + id,
  { 'aria-labelledby': id + '-title' }, h('h2#' + id + '-title', title), ...children);

function duration(seconds) {
  const min = Math.round(seconds / 60);
  return min < 60 ? min + ' min' : Math.floor(min / 60) + ' h ' + min % 60 + ' min';
}

function clock(seconds) {
  const s = Math.round(seconds);
  const pad = n => String(n).padStart(2, '0');
  const m = Math.floor(s / 60);
  return (m >= 60 ? Math.floor(m / 60) + ':' + pad(m % 60) : m) + ':' + pad(s % 60);
}

function table(title, headers, body) {
  return h('div.table-scroll', { tabindex: 0, role: 'region', 'aria-label': title },
    h('table.data-table', h('caption.sr-only', title),
      h('thead', h('tr', headers.map(t => h('th', { scope: 'col' }, t)))),
      h('tbody', body.map(([name, ...rest]) => h('tr', h('th', { scope: 'row' }, name),
        rest.map(value => h('td', value)))))));
}

function select(label, pairs) {
  const input = h('select', pairs.map(([value, title]) => h('option', { value }, title)));
  const node = h('label', label, input);
  return { input, node };
}

function waitChart(data, plan, deadline) {
  const high = Math.ceil(Math.max(plan.peak, deadline || 0) / 300) * 300;
  const positions = value => (100 * value / high) + '%';
  const days = [plan.lag.slice(0, data.split), plan.lag.slice(data.split)];
  const plot = h('div.host-plot', { role: 'img', 'aria-label':
    'Wait after each video in the simulation with the longest delay. Peak ' + clock(plan.peak) + '.' },
    [0, 0.5, 1].map(v => h('span.host-rule', { style: { bottom: positions(v * high) } },
      h('span', num(v * high / 60, v * high % 60 ? 1 : 0)))),
    days.map((day, d) => h('div.host-day', { style: { flex: String(day.length) } },
      h('span.host-day-name', (d ? 'Sunday' : 'Saturday') + ' · ' + day.length),
      day.map((lag, i) => h('span.host-bar', {
        class: lag === plan.peak ? 'peak' : deadline && lag > deadline ? 'late' : '',
        title: data.keys[i + (d ? data.split : 0)] + ' · ' + clock(lag),
        style: { height: positions(lag) },
      })))),
    deadline ? h('span.host-target', { style: { bottom: positions(deadline) } }) : null);
  return h('figure.host-graph', h('figcaption', 'Minutes from upload to labeled replay',
    deadline ? h('span', 'Target ' + deadline / 60 + ' min') : null), plot,
    note('One bar per video in publication order. Gold marks the longest wait across 48 simulated runs.'));
}

function finishChart(rows, plan) {
  // Compare like hardware for one to four hosts, or the distinct 5090 quotes in the scale study.
  const type = r => r.id.replace(/^\d+x/, '');
  const series = rows.filter(r => type(r) === type(plan)).sort((a, b) => a.gpus - b.gpus);
  const max = Math.max(...series.map(r => r.elapsed));
  return h('figure.host-graph', h('figcaption', 'Time to finish all 95 matches'),
    series.filter(r => r.gpus <= 4 || [6, 8, 12, 16].includes(r.gpus)).map(r =>
      h('div.host-scale.tnum', { class: r.id === plan.id ? 'chosen' : '' },
        h('span', r.gpus + (r.gpus === 1 ? ' GPU' : ' GPUs')),
        h('span', h('i', { style: { width: 100 * r.elapsed / max + '%' } })),
        duration(r.elapsed), h('strong', money(r.cost)))),
    note('All videos are ready at startup. More hosts split the work and raise the combined hourly rate.'));
}

function planner(data) {
  const goal = select('Goal', [['hour', 'Live · Within an hour'], ['half', 'Live · Within 30 minutes'],
    ['instant', 'Live · Shortest peak wait'], ['pace', 'Live · Keep pace only'],
    ['cost', 'Completed · Lowest bill'], ['speed', 'Completed · Fastest finish']]);
  const pool = select('Rental options', [['all', 'Runpod and Vast.ai quotes'], ['tested', 'Benchmark rates only'], ['runpod', 'Runpod only']]);
  const limit = select('GPU limit', [[4, 'Up to 4'], [3, 'Up to 3'], [2, 'Up to 2'], [1, 'One GPU'], [16, 'Up to 16']]);
  const speed = select('Job duration', [[1, 'As timed'], [1.1, '10% longer'], [1.2, '20% longer']]);
  const pace = select('Required pace', [[510, 'San Diego · 8:30'], [545, 'TBA median · 9:05'], [420, 'Every 7 min'], [480, 'Every 8 min'], [600, 'Every 10 min']]);
  const settings = h('div.host-controls', goal.node, pool.node, limit.node, speed.node, pace.node);
  const result = h('div.host-result');
  const options = h('div.host-options');
  function refresh() {
    const live = !['cost', 'speed'].includes(goal.input.value);
    const scale = !live && pool.input.value === 'all' && speed.input.value === '1';
    if (!scale && limit.input.value === '16') limit.input.value = '4';
    limit.input.lastElementChild.disabled = !scale;
    pace.node.hidden = !live;
    const params = { goal: goal.input.value, cap: +limit.input.value, factor: +speed.input.value,
      pool: pool.input.value, pace: +pace.input.value };
    const { rows, best, deadline } = comparePlans(data.plans, params);
    const plan = best || rows[0];
    const measure = r => live ? clock(r.peak) : duration(r.elapsed);
    const metric = (label, value) => h('div', h('dt', label), h('dd.tnum', value));
    result.replaceChildren(
      h('div', { role: 'status' },
        !best ? h('p.host-warning', 'No setup meets these limits. This example falls short. Try a different rental option or GPU limit.') : null,
        h('h3', fleetName(plan.id)),
        h('dl.host-summary', metric('Estimated bill', money(plan.cost)),
          metric(live ? 'Peak wait' : 'Total time', measure(plan)),
          metric(live ? 'Matches/hr' : 'Hourly rate', live ? num(plan.capacity, 2) : money(plan.rate)))),
      live ? waitChart(data, plan, deadline) : finishChart(rows, plan));
    const preview = rows.slice(0, 6);
    options.replaceChildren(
      note(live ? 'Hosts must sustain ' + num(3600 / params.pace, 2) + ' matches per hour. Wait starts when each video posts. The pace filter leaves the actual upload times unchanged.'
        : 'The lowest bill has no time cutoff. The 16-GPU comparison uses distinct RTX 5090 quotes at the measured speed.'),
      table('Leading rental options', ['Setup', 'Per hour', 'Event bill', live ? 'Median wait' : 'Per match',
        live ? 'Peak wait' : 'Total time', live ? 'Meets goal' : 'GPUs'],
      preview.map(r => [fleetName(r.id), money(r.rate), money(r.cost), live ? clock(r.median) : money(r.cost / data.keys.length),
        measure(r), live ? r.reason || 'Yes' : r.gpus])));
  }
  settings.addEventListener('change', refresh);
  refresh();
  return h('div.host-tool', h('div.host-panel', settings, result),
    h('details.host-details', h('summary', 'Compare the leading setups'), options));
}

async function load(name) {
  const response = await fetch(base + name + '.json');
  if (!response.ok) throw new Error('Could not load the hosting guide.');
  return response.json();
}

export async function render() {
  const [guide, data] = await Promise.all([load('guide'), load('plans')]);
  const { prices, benchmarks, charts } = guide;
  const chart = (key, title) => {
    const url = base + key + '.svg';
    return h('details.host-details', h('summary', title),
      h('a.host-chart', { href: url, target: '_blank', rel: 'noopener' },
        h('img', { src: url, alt: charts[key], loading: 'lazy', decoding: 'async' }),
        'Open full-size chart'));
  };
  const sections = [
    ['planner', 'Event planner'], ['benchmarks', 'Benchmarks'], ['hardware', 'Hardware'],
    ['pipeline', 'Pipeline'], ['pricing', 'Rental prices'], ['method', 'Method'],
  ];
  const intro = h('header.host-intro',
    h('h1.page-title', 'Hosting Parallax'),
    h('p.lede', 'Estimate the time and cost of turning match videos into scouting data.'),
    h('nav', { 'aria-label': 'On this page' }, sections.map(([id, name]) => link('#' + id, name))));
  const costs = heading('planner', 'Plan a 95-match event',
    h('p', 'We used the upload times from ', link('https://www.thebluealliance.com/event/2026casnd', 'San Diego 2026'),
      ' and four Curie benchmarks to model team identification, scoring and replay video at 10 fps.'),
    planner(data),
    note('December 16, 2026 prices. Quotes assume the benchmark GPU’s speed. Live waits start at video publication. Bills include setup and daytime breaks. Bandwidth and extra storage cost more. ', link('#method', 'How we estimated costs')),
    chart('07-event-cost', 'Five scenarios for a full event'),
    chart('08-live-fleets', 'Can multiple cheaper GPUs keep up?'),
    chart('09-completed-scaling', 'Scaling a completed event to 16 hosts'));
  const times = heading('benchmarks', 'Four matches on the clock',
    h('p', 'We timed Curie qualification matches 12 through 15 from the first submission to the last labeled replay. The dual L40S setup finished first. A single RTX 5090 took about three minutes longer for less than half the rental cost.'),
    table('Curie four-match benchmark', ['Host', 'Schedule', 'Batch time', 'Matches/hr', 'Batch cost', 'Bumper checks'],
      benchmarks.map(r => [r.host, r.schedule, clock(r.seconds), num(+r.matches_per_hour, 2),
        r.currency === 'CU' ? num(+r.batch_cost, 2) + ' CU' : money(r.batch_cost), r.correct + ' / 91'])),
    note('Times exclude setup and upload. Colab charges compute units (CU). We priced a single L40S at half the dual rate because the second GPU sat idle during that test.'),
    h('p', 'All four setups agreed on eight alliance scores, with a mean absolute error of 3.5 points against the official finals. Individual team estimates differed by as much as 32.3 points between the 5090 and one L40S. The 91 readable bumper samples are too few to rank hardware by accuracy.'),
    chart('03-hosts', 'Compare cloud, desktop and MacBook timings'),
    chart('04-replay-throughput', 'Time between finished replays'),
    download('benchmark.csv', 'Download benchmark results (CSV)'));
  const hardware = heading('hardware', 'Choosing a machine',
    h('p', 'For Linux with NVIDIA CUDA and a local Gemma reader, start with these planning targets. GPU memory determines how many camera views and models can fit at once.'),
    table('Hardware planning targets', ['Resource', 'Practical minimum', 'Recommended for batches'], [
      ['GPU memory', '24 GB · RTX 3090 or 4090', '48 GB · L40S or similar'],
      ['Processor', '4 fast CPU cores', '16 vCPUs'], ['System RAM', '32 GB', '64 GB'],
      ['Free SSD space', '60 GB', '150 GB'], ['Team reader', 'Load after tracking', 'Keep Gemma loaded'],
    ]),
    h('p', 'With Gemma loaded, the 32 GB RTX 5090 tracked one camera view at a time and the 48 GB L40S tracked two. The 5090 host spent less time on analysis and finished the batch sooner. On a MacBook with an M5 Pro and 24 GB of unified memory, we used a hosted reader.'),
    chart('05-hardware', 'Hardware guide for a local or hosted reader'));
  const pipeline = heading('pipeline', 'How matches share a GPU',
    h('p', 'YOLO and RT-DETR find robots and bumpers. SAM 3 helps track robots between frames. Gemma and PARSeq read bumper numbers and check identities against the roster. Meanwhile the CPU reads the scoreboard, tracks fuel and draws the video overlay.'),
    h('p', 'Staggering lets one match track while the previous match finishes analysis and team labels. On one L40S the four replays took 40:25. Putting the same stages back to back gives an estimated 1:01:53.'),
    chart('01-match-pipeline', 'See when each model runs and which processor it uses'),
    chart('02-staggering', 'Sequential and staggered timelines'),
    link('/how-it-works', 'How Parallax tracks and scores a match'));
  function priceRow(row) {
    const managed = row.usd_hour.slice(0, 4).filter(n => n != null);
    return [row.gpu, row.vram_gb + ' GB', ...row.usd_hour.map((rate, i) => {
      if (rate == null) return '–';
      return i < 4 && managed.length > 1 && rate === Math.min(...managed)
        ? h('strong.host-low', h('span.sr-only', 'Lowest managed rate '), money(rate)) : money(rate);
    })];
  }
  const rates = heading('pricing', 'Hourly GPU prices',
    h('p', 'Single-GPU rates in US dollars on December 16, 2026. Teal shows the lowest of two or more managed quotes. Vast.ai lists offers from individual hosts. A dash means we found no matching quote.'),
    table('Single GPU hourly prices', ['GPU', 'VRAM', ...prices.providers], prices.rows.map(priceRow)),
    note('Check current rates at ', prices.providers.map((name, i) => [i === prices.providers.length - 1 ? ' and ' : i ? ', ' : '', link(prices.sources[name], name)]), '.'),
    h('p', 'We used Runpod Secure Cloud, AI Badgr Tier 1, Jarvislabs on-demand VMs and Lambda single-GPU instances. The Vast.ai quotes include 120 GB of disk. AI Badgr, Jarvislabs and Lambda are price comparisons only. We have not run Parallax there.'),
    chart('10-provider-rates', 'Compare the lowest managed quotes by GPU'),
    download('provider-prices.csv', 'Download hourly and 20-hour prices (CSV)'));
  const method = heading('method', 'What the estimates cover',
    h('p', 'Across 11,679 qualification intervals at 179 district and regional events in 2026, the median start gap was 9:05. We used consecutive starts less than 30 minutes apart from ', link('https://www.thebluealliance.com/apidocs/v3', 'The Blue Alliance'), '. In San Diego, the median was 8:44 between starts and 8:30 between same-day uploads. Three videos arrived within 93 seconds.'),
    chart('06-video-arrivals', 'Match starts and actual video publication times'),
    h('p', 'Live estimates use YouTube publication times and allow one minute for pickup. We budget ten minutes per host startup and shut down overnight. For a completed event all videos are available at once. Hosts run until the last replay finishes.'),
    h('p', 'We varied the order of four measured workloads across 48 trials. The planner reports the mean rental bill and the longest wait across trials. It checks sustained capacity after warmup, so the rate can exceed the short batch average. A live setup must keep pace and meet its deadline on every simulated match.'),
    h('p', 'Only Runpod and Vast.ai appear as rentals in the model. Alternative quotes apply the desktop timing to a 3090, Colab to an L4, Runpod to an L40S and the tested 5090 to other 5090s. Hardware availability, host CPUs, network limits and failures can change the result. The tests exclude announcer analysis and defense.'),
    download('schedule.csv', 'Download San Diego video timestamps (CSV)'));
  return { title: 'Hosting', node: h('article.wrap.page-pad.host-guide', intro, costs, times, hardware, pipeline, rates, method) };
}
