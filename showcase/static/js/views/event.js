import {
  h, num, pct, isNum, fmtUnit, fmtSignedSec, fmtDateRange, matchHref, teamHref,
  eventDownloadHref, DATA_FORMAT_URL, archHeight, archHeightValue, archTag,
  defenseTag, announcerTag, ANNOUNCER_ISSUES, ANNOUNCER_TYPE, fmtAnnouncerWhen,
} from '../ui.js';
import { getEvent, mediaUrl } from '../data.js';
import { loadField, FieldView, drawCells, drawHub, allianceExtent, season, DEFAULT_FIELD_M } from '../field.js';

// Team table columns: [key, header, unit]
const COLS = [
  ['n_matches', 'Matches', 'int'],
  ['coverage', 'Tracked', '%'],
  ['points_per_match', 'HUB pts / match', 'pts'],
  ['shots_per_match', 'Shots / match', 'balls'],
  ['peak_fire_rate_bps', 'Peak fire rate', 'balls/s'],
  ['intake_balls_per_match', 'Fuel collected / match', 'balls'],
  ['avg_speed_mps', 'Avg speed', 'm/s'],
  ['cycles_per_min', 'Cycles / min', null],
  ['def_s_per_match', 'Defense / match', 's/match'],
  ['opp_side_frac', 'Opp. side', '%'],
];

/** Reorder existing <tr> nodes in place so DOM identity and focus stay intact. */
function reorderRows(tbody, orderedRows) {
  const move = typeof tbody.moveBefore === 'function';
  for (const tr of orderedRows) {
    if (move) tbody.moveBefore(tr, null); else tbody.append(tr);
  }
}

export async function render({ ev }) {
  const event = await getEvent(ev);
  const views = [];
  const field = await loadField(event.field);
  const st = event.stats || {};
  const matches = Array.isArray(event.matches) ? event.matches : [];
  const teams = Array.isArray(event.teams) ? event.teams : [];
  const leaders = Array.isArray(event.leaders) ? event.leaders : [];

  const where = [fmtDateRange(event.start_date, event.end_date), event.city].filter(Boolean).join(', ');
  const statBits = [
    isNum(st.n_matches) && `${num(st.n_matches)} matches`,
    isNum(st.n_teams) && `${num(st.n_teams)} teams`,
    isNum(st.robot_hours_tracked) && `${num(st.robot_hours_tracked, 1)} robot-hours tracked`,
    isNum(st.labelled_frac) && `${pct(st.labelled_frac)} of on-field robot time has a team number on it`,
    isNum(st.shots_counted) && `${num(st.shots_counted)} shots counted`,
    isNum(st.n_videos) && st.n_videos > 0 && `${num(st.n_videos)} ${st.n_videos === 1 ? 'match has' : 'matches have'} a replay video`,
  ].filter(Boolean);

  const header = h('header.page-head',
    h('p.crumbs', h('a', { href: '/events' }, 'Events')),
    h('h1.page-title', event.name || event.event_key, event.year ? h('span.title-year.tnum', ` ${event.year}`) : null),
    where ? h('p.page-meta', where) : null,
    statBits.length ? h('ul.stat-list', statBits.map((b) => h('li', b))) : null,
    exportControls(ev, event, teams));

  // ---- leader boards
  const boards = leaders.length ? h('section.section', { 'aria-labelledby': 'leaders-title' },
    h('h2#leaders-title', 'Leaders'),
    h('p.section-note', 'Teams with too little tracked time are left off these boards. Rankings sort teams into tiers well; a team 12th versus 15th is inside the noise.'),
    h('div.board-grid', leaders.map((b) => board(ev, b)))) : null;

  // ---- event-wide maps
  let mapsSec = null;
  const maps = event.maps;
  if (maps && (maps.shoot_cells?.length || maps.pass_cells?.length)) {
    const L = (event.field && event.field.field_m && event.field.field_m[0]) || DEFAULT_FIELD_M[0];
    const g = maps.grid || { cell_m: 0.5 };
    const allCells = [...(maps.shoot_cells || []), ...(maps.pass_cells || [])];
    const maxX = Math.max(...allCells.map((c) => (c[0] + 1) * (g.cell_m || 0.5)));
    const xr = allianceExtent(L, maxX);
    const hub = season(event.year)?.hub;
    const mk = (cells, rgb, label) => {
      const fv = new FieldView({
        field, year: event.year, perspective: 'alliance', tone: 'grey', xRange: xr, margin: 0.15, label,
        draw: (ctx, mp) => { drawCells(ctx, mp, g, cells, { rgb, max: 1 }); drawHub(ctx, mp, hub); },
      });
      views.push(fv);
      return fv.el;
    };
    mapsSec = h('section.section', { 'aria-labelledby': 'maps-title' },
      h('h2#maps-title', 'Where the event shot and passed from'),
      h('p.section-note', 'Every team folded onto one side of the field: own alliance wall on the left, so red and blue matches stack up. Brighter cells had more volleys. The cross is the HUB, with rings at 2 m and 4 m.'),
      h('div.map-pair',
        maps.shoot_cells?.length ? h('figure.map-fig', mk(maps.shoot_cells, [245, 184, 61], 'Heatmap of where shooting volleys started, all teams, alliance perspective. Most shots come from inside the own alliance zone near the HUB.'), h('figcaption', h('span.key-swatch.key-shot', { 'aria-hidden': 'true' }), 'Shooting')) : null,
        maps.pass_cells?.length ? h('figure.map-fig', mk(maps.pass_cells, [95, 212, 224], 'Heatmap of where passing volleys started, all teams, alliance perspective. Passes come from the neutral zone and beyond.'), h('figcaption', h('span.key-swatch.key-pass', { 'aria-hidden': 'true' }), 'Passing')) : null));
  }

  // ---- matches
  const withVideo = matches.filter((m) => m.video);
  const listEl = h('ol.match-list');
  const countEl = h('p.match-count', { 'aria-live': 'polite' });
  let filter = 'all', q = '';
  const renderList = () => {
    const tn = q.trim().replace(/\D/g, '');
    const rows = matches.filter((m) => (filter === 'all' || m.video)
      && (!tn || [...(m.red || []), ...(m.blue || [])].some((t) => String(t) === tn)));
    listEl.replaceChildren(...rows.map((m) => matchRow(ev, m, tn)));
    countEl.textContent = rows.length === matches.length ? `${matches.length} matches`
      : `${rows.length} of ${matches.length} matches${tn ? ` with team ${tn}` : ''}${filter === 'video' ? ', replay video only' : ''}`;
    if (!rows.length) listEl.replaceChildren(h('li.empty', tn ? `No match with team ${tn}${filter === 'video' ? ' has a replay video' : ''}.` : 'No matches match this filter.'));
  };
  const seg = h('div.seg', { role: 'group', 'aria-label': 'Which matches to show' },
    ...[['all', 'All matches'], ['video', `With replay video (${withVideo.length})`]].map(([v, l]) => {
      const b = h('button.seg-btn', { type: 'button', 'aria-pressed': String(v === filter) }, l);
      b.addEventListener('click', () => { filter = v; seg.querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); renderList(); });
      return b;
    }));
  const search = h('input.search', { type: 'search', inputmode: 'numeric', placeholder: 'Team number', 'aria-label': 'Show only matches with this team number', autocomplete: 'off' });
  search.addEventListener('input', () => { q = search.value; renderList(); });
  renderList();

  const thumbs = withVideo.length ? h('ul.thumb-row', withVideo.map((m) => h('li',
    h('a.thumb-card', { href: matchHref(ev, m.match_key) },
      m.thumb ? h('img', { src: mediaUrl(m.thumb), alt: '', loading: 'lazy', width: 320, height: 180 }) : h('span.thumb-blank', { 'aria-hidden': 'true' }),
      h('span.thumb-label', m.label || m.match_key),
      h('span.thumb-teams', h('span.cap-red', (m.red || []).join(' ')), h('span.cap-blue', (m.blue || []).join(' '))))))) : null;

  const matchSec = h('section.section', { 'aria-labelledby': 'matches-title' },
    h('h2#matches-title', 'Matches'),
    thumbs ? h('h3.sub-head', 'With a replay video') : null,
    thumbs,
    h('div.list-tools', seg, h('label.search-wrap', h('span.sr-only', 'Team number'), search), countEl),
    listEl);

  // ---- team table, defense, announcer, archetypes
  const teamSec = teams.length ? teamTable(ev, teams) : null;
  const defSec = teams.some((t) => t.defense) ? defenseSection(ev, teams, event.defense) : null;
  const annSec = event.announcer && event.announcer.n_matches_heard > 0
    ? announcerSection(ev, teams, event.announcer) : null;
  const archSec = teams.some((t) => t.archetype) ? archetypeTable(ev, teams, event.archetypes) : null;

  const node = h('div.wrap.page-pad.event-page', header, boards, mapsSec, defSec, annSec, archSec, teamSec, matchSec);
  return {
    title: `${event.name || event.event_key}${event.year ? ` ${event.year}` : ''}`,
    node,
    destroy() { views.forEach((v) => v.destroy()); },
  };
}

// ---- event export: full download + native <details> picker for specific scouting sections
function exportControls(ev, event, teams) {
  const hasShooting = !!(event.maps || teams.some((t) => isNum(t.points_per_match) || isNum(t.shots_per_match)));
  const hasDefense = !!(event.defense || teams.some((t) => t.defense));
  const hasAnnouncer = !!(event.announcer && event.announcer.n_matches_heard > 0);
  const hasArch = !!(event.archetypes || teams.some((t) => t.archetype));
  const options = [
    ['summary', 'Team summary & leaders', 'Per-team stats, ranks, facts, photos and highlight links'],
    hasShooting ? ['shooting', 'Shooting & passing', 'Shot/pass heatmaps, distance histograms and volleys'] : null,
    ['auto', 'Auto paths', 'Clustered auto routines and trajectories for every team'],
    (event.year || 0) >= 2026 ? ['heatmaps', 'Shift heatmaps', 'Time spent on the field by match phase'] : null,
    hasDefense ? ['defense', 'Defense', 'Crossing/zone/neutral defense played & received, blocks, delays and episodes'] : null,
    hasAnnouncer ? ['announcer', 'Announcer notes', 'Webcast commentary callouts with quotes, match clock and video links'] : null,
    hasArch ? ['archetypes', 'Robot archetypes', 'Trench/bump height class, measured height and drum/turret shooter'] : null,
    ['matches', 'Match tracking & paths', 'Frame-by-frame robot paths for every match (largest file)'],
  ].filter(Boolean);

  const checks = [];
  const customLink = h('a.btn.btn-quiet.export-custom-btn', { href: eventDownloadHref(ev), download: true }, 'Download selected (JSON)');
  const hint = h('span.export-hint', { 'aria-live': 'polite' });

  const sync = () => {
    const picked = checks.filter((c) => c.input.checked).map((c) => c.key);
    if (!picked.length) {
      customLink.removeAttribute('href');
      customLink.setAttribute('aria-disabled', 'true');
      customLink.classList.add('is-disabled');
      customLink.textContent = 'Select at least one section';
      hint.textContent = '';
      return;
    }
    customLink.removeAttribute('aria-disabled');
    customLink.classList.remove('is-disabled');
    const allPicked = picked.length === options.length;
    customLink.href = allPicked ? eventDownloadHref(ev) : eventDownloadHref(ev, picked);
    customLink.textContent = allPicked
      ? 'Download all sections (JSON)'
      : `Download ${picked.length} ${picked.length === 1 ? 'section' : 'sections'} (JSON)`;
    hint.textContent = allPicked ? 'Full event export.' : `Includes: ${picked.join(', ')}.`;
  };

  const grid = h('div.export-grid', options.map(([key, label, desc]) => {
    const input = h('input', { type: 'checkbox', name: 'export-section', value: key, checked: key !== 'matches' });
    input.addEventListener('change', sync);
    checks.push({ key, input });
    return h('label.export-check',
      input,
      h('span.export-check-text',
        h('strong', label),
        h('span.export-check-desc', desc)));
  }));

  const selAll = h('button.btn.btn-quiet.btn-small', { type: 'button' }, 'Select all');
  const selNone = h('button.btn.btn-quiet.btn-small', { type: 'button' }, 'Clear');
  selAll.addEventListener('click', () => { checks.forEach((c) => { c.input.checked = true; }); sync(); });
  selNone.addEventListener('click', () => { checks.forEach((c) => { c.input.checked = false; }); sync(); });
  sync();

  const picker = h('details.export-picker',
    h('summary.export-summary', 'Export specific sections'),
    h('div.export-panel',
      h('fieldset.export-fieldset',
        h('legend.sr-only', 'Scouting sections to include in the JSON export'),
        grid),
      h('div.export-actions', customLink, selAll, selNone, hint)));

  return h('div.export-wrap',
    h('div.download-row',
      h('a.btn.btn-quiet', { href: eventDownloadHref(ev), download: true }, 'Download all event data (JSON)'),
      h('a.download-format', { href: DATA_FORMAT_URL, target: '_blank', rel: 'noopener' },
        'Data format', h('span.sr-only', ' (opens in a new tab)')),
      h('p.download-note', 'One file with every match, team and scouting section, or pick just the sections you need below.')),
    picker);
}

function board(ev, b) {
  const top = Array.isArray(b.top) ? b.top.filter((r) => isNum(r.value)) : [];
  const max = Math.max(...top.map((r) => r.value), 0) || 1;
  return h('article.board',
    h('h3.board-title', b.title || b.key, b.unit && b.unit !== '%' ? h('span.board-unit', ` (${b.unit})`) : null),
    b.blurb ? h('p.board-blurb', b.blurb) : null,
    top.length ? h('ol.bars', top.map((r, i) => h('li.bar-row',
      h('span.bar-rank.tnum', String(i + 1)),
      h('a.bar-team.tnum', { href: teamHref(ev, r.team_number) }, String(r.team_number)),
      h('span.bar-track', { 'aria-hidden': 'true' }, h('span.bar-fill', { style: { width: `${Math.max(2, r.value / max * 100)}%` } })),
      h('span.bar-val.tnum', fmtUnit(r.value, b.unit))))) : h('p.empty', 'No ranked teams yet.'));
}

function matchRow(ev, m, hl) {
  const team = (t) => h(`span.mt${String(t) === hl ? '.hl' : ''}`, String(t));
  return h('li.match-row',
    h('a.match-link', { href: matchHref(ev, m.match_key) },
      h('span.match-label', m.label || m.match_key),
      h('span.match-al.al-red', h('span.sr-only', 'Red: '), (m.red || []).map(team)),
      h('span.match-al.al-blue', h('span.sr-only', 'Blue: '), (m.blue || []).map(team)),
      h('span.match-flag', m.video ? h('span.flag-video', 'Replay') : '')));
}

/**
 * Shared accessible sortable table: creates each <tr> once and moves rows in place on sort,
 * keeps aria-sort only on the active column header, and announces sort order via role="status".
 */
function buildSortableTable({ ev, rows0, cols, cls = '', caption, captionId, defaultSort = 'team_number', defaultDir = 1, ascKeys = ['team_number'], rowCls = () => '', rowExtra = () => null }) {
  let sortKey = defaultSort, dir = defaultDir;
  const status = h('p.sr-only', { role: 'status' });
  const trs = rows0.map((t) => ({
    t,
    tr: h(`tr${rowCls(t)}`,
      h('th', { scope: 'row' },
        h('a', { href: teamHref(ev, t.team_number) }, String(t.team_number)),
        rowExtra(t)),
      cols.map((c) => h('td.tnum', c.cell(t)))),
  }));
  const tbody = h('tbody', trs.map((x) => x.tr));
  const ths = [];
  const applySort = (announce = false) => {
    const col = cols.find((c) => c.key === sortKey);
    const val = (t) => (col ? col.val(t) : t.team_number);
    const ordered = [...trs].sort((a, b) => {
      const va = val(a.t), vb = val(b.t);
      if (!isNum(va) && !isNum(vb)) return a.t.team_number - b.t.team_number;
      if (!isNum(va)) return 1;
      if (!isNum(vb)) return -1;
      return (va - vb) * dir || a.t.team_number - b.t.team_number;
    });
    reorderRows(tbody, ordered.map((x) => x.tr));
    const dirName = dir > 0 ? 'ascending' : 'descending';
    ths.forEach(({ th, key }) => {
      if (key === sortKey) th.setAttribute('aria-sort', dirName);
      else th.removeAttribute('aria-sort');
    });
    if (announce) {
      const label = col ? col.label : 'Team';
      status.textContent = `Sorted by ${label}, ${dirName}, ${ordered.length} rows`;
    }
  };
  const headCell = (key, label, left = false) => {
    const btn = h('button.sort-btn', { type: 'button', 'aria-description': 'Sortable' },
      label, h('span.sort-ind', { 'aria-hidden': 'true' }));
    const th = h(`th${left ? '.th-left' : ''}`, { scope: 'col' }, btn);
    btn.addEventListener('click', () => {
      if (sortKey === key) dir = -dir;
      else { sortKey = key; dir = ascKeys.includes(key) ? 1 : -1; }
      applySort(true);
    });
    ths.push({ th, key });
    return th;
  };
  const table = h(`table.data-table${cls}`,
    h(`caption.sr-only#${captionId}`, caption),
    h('thead', h('tr', headCell('team_number', 'Team', true), cols.map((c) => headCell(c.key, c.label, !!c.left)))),
    tbody);
  applySort(false);
  return h('div.table-block',
    status,
    h('div.table-scroll', { tabindex: 0, role: 'region', 'aria-labelledby': captionId }, table));
}

// ---- defense (2026: crossing / zone / neutral defense played and received)
const DEF_ORDER = { crossing: 0, zone: 1, neutral: 2, mixed: 3 };

function defenseSection(ev, teams, summary) {
  const rows0 = teams.filter((t) => t.defense);
  const D = (t) => t.defense || {};
  const cols = [
    { key: 'def_s', label: 'Defense / match', val: (t) => D(t).def_s_per_match, cell: (t) => fmtUnit(D(t).def_s_per_match, 's/match') },
    { key: 'main_type', label: 'Main type', left: true, val: (t) => DEF_ORDER[D(t).main_type] ?? null, cell: (t) => defenseTag(D(t).main_type) },
    { key: 'crossing', label: 'Crossing', val: (t) => D(t).crossing_s_per_match, cell: (t) => fmtUnit(D(t).crossing_s_per_match, 's') },
    { key: 'zone', label: 'Zone', val: (t) => D(t).zone_s_per_match, cell: (t) => fmtUnit(D(t).zone_s_per_match, 's') },
    { key: 'neutral', label: 'Neutral', val: (t) => D(t).neutral_s_per_match, cell: (t) => fmtUnit(D(t).neutral_s_per_match, 's') },
    { key: 'hold', label: 'Holds', val: (t) => D(t).hold_s_per_match, cell: (t) => fmtUnit(D(t).hold_s_per_match, 's') },
    { key: 'matches_def', label: 'Matches ≥10 s', val: (t) => D(t).matches_defending, cell: (t) => num(D(t).matches_defending) },
    { key: 'blocks', label: 'Blocks', val: (t) => D(t).blocks, cell: (t) => num(D(t).blocks) },
    { key: 'block_delay', label: 'Delay caused', val: (t) => D(t).block_delay_s, cell: (t) => fmtSignedSec(D(t).block_delay_s) },
    { key: 'defended', label: 'Defended / match', val: (t) => D(t).defended_s_per_match, cell: (t) => fmtUnit(D(t).defended_s_per_match, 's/match') },
    { key: 'cross_delay', label: 'Own delay', val: (t) => D(t).cross_delay_s, cell: (t) => fmtSignedSec(D(t).cross_delay_s) },
    { key: 'opp_side', label: 'Opp. side', val: (t) => D(t).opp_side_frac ?? t.opp_side_frac, cell: (t) => fmtUnit(D(t).opp_side_frac ?? t.opp_side_frac, '%') },
  ];
  const cr = (summary && summary.crossing) || {};
  const bits = [];
  if (summary && isNum(summary.defending_robot_matches) && isNum(summary.robot_matches)) {
    bits.push(`${num(summary.defending_robot_matches)} of ${num(summary.robot_matches)} robot-matches had ≥10 s of defense`);
  }
  if (isNum(cr.clean_median_s) && isNum(cr.blocked_median_s)) {
    bits.push(`crossings home: ${num(cr.clean_median_s, 1)} s clean vs ${num(cr.blocked_median_s, 1)} s blocked${isNum(cr.paired_delay_s) ? ` (${fmtSignedSec(cr.paired_delay_s)} paired)` : ''}`);
  }
  const excl = (summary && Array.isArray(summary.excluded) ? summary.excluded : []);
  if (excl.length) {
    bits.push(`${excl.length} hand-checked robot-${excl.length === 1 ? 'match' : 'matches'} excluded`);
  }
  const table = buildSortableTable({
    ev, rows0, cols, cls: '.def-table',
    caption: 'Defense played and received for every team at this event. Select a column header to sort.',
    captionId: 'def-table-cap', defaultSort: 'def_s', defaultDir: -1,
    ascKeys: ['team_number', 'main_type'],
    rowCls: (t) => (D(t).low_data ? '.low-data' : ''),
    rowExtra: (t) => (D(t).low_data ? h('span.low-flag', 'few data') : null),
  });
  return h('section.section', { 'aria-labelledby': 'defense-title' },
    h('h2#defense-title', 'Defense'),
    bits.length ? h('ul.stat-list', bits.map((b) => h('li', b))) : null,
    h('p.section-note', 'Read from robot positions in teleop whenever both robots are tracked (so seconds are a lower bound). ',
      'Crossing = blocking a robot heading home across its barrier (holds = target hidden behind the hub); zone = contact inside the opponent’s alliance zone; neutral = contact on the home side in the neutral zone. ',
      'Blocks and delays measure opponent crossings home that started contested versus clean.'),
    table);
}

// ---- announcer notes (webcast commentary transcribed & parsed per team)
function announcerSection(ev, teams, summary) {
  const by = summary.by_type || {};
  const bits = [
    `${num(summary.n_matches_heard)} of ${num(summary.n_matches)} matches transcribed`,
    `${num(summary.n_events)} total mentions`,
    by.dead ? `${num(by.dead)} dead` : null,
    by.stuck ? `${num(by.stuck)} stuck` : null,
    by.broken ? `${num(by.broken)} broken` : null,
    by.tipped ? `${num(by.tipped)} tipped` : null,
    by.defense_played ? `${num(by.defense_played)} playing defense` : null,
    by.penalty ? `${num(by.penalty)} penalties` : null,
  ].filter(Boolean);

  const issues = Array.isArray(summary.issues) ? summary.issues : [];
  let issueFilter = 'all';
  const issueList = h('ol.an-list');
  const issueCount = h('p.match-count', { 'aria-live': 'polite' });
  const renderIssues = () => {
    const shown = issueFilter === 'all' ? issues : issues.filter((n) => n.type === issueFilter);
    issueCount.textContent = shown.length === issues.length
      ? `${issues.length} issue ${issues.length === 1 ? 'callout' : 'callouts'}`
      : `${shown.length} of ${issues.length} issue callouts`;
    if (!shown.length) {
      issueList.replaceChildren(h('li.empty', 'No callouts of this type in the transcribed matches.'));
      return;
    }
    issueList.replaceChildren(...shown.map((n) => h('li.an-item',
      h('span.an-when',
        h('a.an-match', { href: matchHref(ev, n.match_key) }, n.label || n.match_key),
        fmtAnnouncerWhen(n) ? h('span.an-clock.tnum', fmtAnnouncerWhen(n)) : null),
      h('a.an-team-link.tnum', { href: teamHref(ev, n.team_number) }, String(n.team_number)),
      announcerTag(n.type),
      h('span.an-quote', `“${n.quote}”`),
      n.youtube_url ? h('a.an-vid', { href: n.youtube_url, target: '_blank', rel: 'noopener noreferrer' },
        'Video', h('span.sr-only', ' (opens YouTube in a new tab)')) : null)));
  };

  let issuesBlock = null;
  if (issues.length) {
    const filters = [['all', `All issues (${issues.length})`],
      ...ANNOUNCER_ISSUES.filter((k) => by[k]).map((k) => [k, `${ANNOUNCER_TYPE[k]} (${by[k]})`])];
    const seg = h('div.seg', { role: 'group', 'aria-label': 'Filter announcer issue callouts' },
      filters.map(([k, label]) => {
        const b = h('button.seg-btn', { type: 'button', 'aria-pressed': String(k === issueFilter) }, label);
        b.addEventListener('click', () => {
          issueFilter = k;
          seg.querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
          renderIssues();
        });
        return b;
      }));
    renderIssues();
    issuesBlock = h('div.an-issues',
      h('h3.sub-head', 'Dead, stuck, broken and tipped callouts'),
      h('div.list-tools', seg, issueCount),
      h('div.an-scroll', { tabindex: 0, role: 'region', 'aria-label': 'Announcer issue callouts' }, issueList));
  }

  const rows0 = teams.filter((t) => t.announcer);
  const N = (t) => t.announcer || {};
  const cols = [
    { key: 'issues', label: 'Issues', val: (t) => N(t).issues, cell: (t) => num(N(t).issues) },
    { key: 'dead', label: 'Dead', val: (t) => N(t).dead, cell: (t) => num(N(t).dead) },
    { key: 'stuck', label: 'Stuck', val: (t) => N(t).stuck, cell: (t) => num(N(t).stuck) },
    { key: 'broken', label: 'Broken', val: (t) => N(t).broken, cell: (t) => num(N(t).broken) },
    { key: 'tipped', label: 'Tipped', val: (t) => N(t).tipped, cell: (t) => num(N(t).tipped) },
    { key: 'issue_m', label: 'Issue matches', val: (t) => N(t).matches_with_issue, cell: (t) => num(N(t).matches_with_issue) },
    { key: 'def_p', label: 'Defending', val: (t) => N(t).defense_played, cell: (t) => num(N(t).defense_played) },
    { key: 'def_r', label: 'Defended', val: (t) => N(t).defended, cell: (t) => num(N(t).defended) },
    { key: 'pen', label: 'Penalties', val: (t) => N(t).penalty, cell: (t) => num(N(t).penalty) },
    { key: 'total', label: 'All notes', val: (t) => N(t).n_mentions, cell: (t) => num(N(t).n_mentions) },
  ];
  const table = rows0.length ? buildSortableTable({
    ev, rows0, cols, cls: '.an-table',
    caption: 'Announcer mention counts by team at this event. Select a column header to sort.',
    captionId: 'an-table-cap', defaultSort: 'issues', defaultDir: -1,
  }) : null;

  return h('section.section', { 'aria-labelledby': 'announcer-title' },
    h('h2#announcer-title', 'Announcer notes'),
    bits.length ? h('ul.stat-list', bits.map((b) => h('li', b))) : null,
    h('p.section-note', 'Transcribed from the webcast audio and matched to each team. Commentary is a hint, not ground truth: announcers follow one or two robots at a time, react a few seconds late and can be wrong, so no note does not mean nothing happened. Open any team page to read all of its quotes.'),
    issuesBlock,
    table ? h('h3.sub-head', 'Mentions by team') : null,
    table);
}

// Robot archetypes: trench or bump bot (from paths and measured height), drum or turret (from the
// balls in flight).
function archetypeTable(ev, teams, summary) {
  const rows0 = teams.filter((t) => t.archetype);
  const A = (t) => t.archetype || {};
  const share = (a) => (isNum(a.crossings) && a.crossings > 0 ? a.trench_crossings / a.crossings : null);
  const hasHeights = rows0.some((t) => archHeight(A(t)));
  const cols = [
    { key: 'build', label: 'Build', left: true, val: (t) => ({ trench: 0, bump: 1 })[A(t).height_class] ?? null, cell: (t) => archTag('build', A(t).height_class) },
    hasHeights ? { key: 'height', label: 'Height', val: (t) => archHeightValue(A(t)), cell: (t) => archHeight(A(t)) || '–' } : null,
    { key: 'trench', label: 'Under the trench', val: (t) => share(A(t)), cell: (t) => (isNum(A(t).crossings) && A(t).crossings > 0 ? `${num(A(t).trench_crossings)} of ${num(A(t).crossings)}` : '–') },
    { key: 'bump', label: 'Over the bump', val: (t) => (isNum(A(t).crossings) && A(t).crossings > 0 ? A(t).bump_crossings : null), cell: (t) => (isNum(A(t).crossings) && A(t).crossings > 0 ? num(A(t).bump_crossings) : '–') },
    { key: 'shooter', label: 'Shooter', left: true, val: (t) => ({ drum: 0, turret: 1 })[A(t).shooter] ?? null, cell: (t) => archTag('shooter', A(t).shooter) },
    { key: 'sbs', label: 'Balls side by side', val: (t) => A(t).side_by_side_rel, cell: (t) => (isNum(A(t).side_by_side_rel) ? `${num(A(t).side_by_side_rel, 2)}×` : '–') },
  ].filter(Boolean);
  const table = buildSortableTable({
    ev, rows0, cols, cls: '.arch-table',
    caption: 'Robot archetypes for every team at this event. Select a column header to sort.',
    captionId: 'arch-table-cap', defaultSort: 'team_number', defaultDir: 1,
    ascKeys: ['team_number', 'build', 'shooter'],
  });
  const hc = (summary && summary.height_class) || {};
  const sh = (summary && summary.shooter) || {};
  const called = (sh.drum || 0) + (sh.turret || 0);
  const bits = summary ? [
    `${num(hc.trench || 0)} trench ${hc.trench === 1 ? 'bot' : 'bots'}, ${num(hc.bump || 0)} bump ${hc.bump === 1 ? 'bot' : 'bots'}${hc.unknown ? `, ${num(hc.unknown)} undecided` : ''}`,
    `shooter type called for ${num(called)} of ${num(rows0.length)} teams (${num(sh.drum || 0)} drum, ${num(sh.turret || 0)} turret)`,
  ] : [];
  const est = summary && summary.height_estimate;
  return h('section.section', { 'aria-labelledby': 'arch-title' },
    h('h2#arch-title', 'Robot archetypes'),
    bits.length ? h('ul.stat-list', bits.map((b) => h('li', b))) : null,
    h('p.section-note', 'Worked out from the tracking alone, with no pit scouting. ',
      'A trench bot fits under the trench', isNum(summary?.trench_clearance_in) ? ` (${num(summary.trench_clearance_in, 2)} in of clearance)` : '', ' and is seen driving through it; a bump bot crosses often and never there. ',
      hasHeights ? 'Heights are measured from the video and are approximate. ' : '',
      est ? `A range means the scale for tall robots rests on an estimate (team ${est.team_number} at about ${num(est.inches)} in). ` : '',
      'A drum launches balls side by side, a turret (or any single-file shooter) one behind another; “not clear” means a person should check. ',
      h('a', { href: '/how-it-works#archetypes' }, 'How this is worked out')),
    table);
}

function teamTable(ev, teams) {
  const cols = COLS.filter(([k]) => teams.some((t) => isNum(t[k]))).map(([k, label, unit]) => ({
    key: k, label,
    val: (t) => t[k],
    cell: (t) => (unit === 'int' ? num(t[k]) : fmtUnit(t[k], unit)),
  }));
  const table = buildSortableTable({
    ev, rows0: teams, cols,
    caption: 'All teams at this event. Select a column header to sort.',
    captionId: 'teams-table-cap', defaultSort: 'team_number', defaultDir: 1,
    rowCls: (t) => (t.low_data ? '.low-data' : ''),
    rowExtra: (t) => (t.low_data ? h('span.low-flag', 'few data') : null),
  });
  return h('section.section', { 'aria-labelledby': 'teams-title' },
    h('h2#teams-title', 'Teams'),
    h('p.section-note', 'Rates per match or per minute, not totals, because tracked time varies from robot to robot. Rows marked “few data” had too little tracked time to rank.'),
    table);
}
