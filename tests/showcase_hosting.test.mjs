import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { comparePlans, fleetName } from '../showcase/static/js/hosting.js';
import { matchRoute } from '../showcase/static/js/routes.js';

const read = file => readFileSync(new URL('../showcase/static/hosting/' + file, import.meta.url), 'utf8');
const { plans, keys, split } = JSON.parse(read('plans.json'));
const compare = (goal, options = {}) =>
  comparePlans(plans, { goal, pool: 'all', pace: 510, cap: 4, factor: 1, ...options });

test('hosting is a deep link to a complete static guide', () => {
  assert.equal(matchRoute('/hosting/').name, 'hosting');
  const guide = JSON.parse(read('guide.json'));
  assert.equal(Object.keys(guide.charts).length, 10);
  for (const chart of Object.keys(guide.charts)) {
    const markup = read(chart + '.svg');
    assert.match(markup, /prefers-color-scheme/);
    assert.doesNotMatch(markup, /<script|<animate|@keyframes/);
  }
  for (const row of guide.prices.rows) assert.equal(row.usd_hour.length, guide.prices.providers.length);
});

test('every displayed live trace covers both days and contains the reported peak', () => {
  assert.deepEqual([keys.length, split], [95, 58]);
  for (const row of plans) {
    assert.doesNotMatch(fleetName(row.id), /undefined/);
    if (row.lag) {
      assert.equal(row.lag.length, keys.length);
      assert.equal(row.peak, Math.max(...row.lag));
    }
  }
});

test('the least expensive qualifying live setup changes with deadline and provider', () => {
  assert.equal(compare('hour').best.id, '1xVQ');
  assert.equal(compare('half').best.id, '2xVQ');
  assert.equal(compare('instant').best.id, '4xVQ');
  assert.equal(compare('half', { cap: 1 }).best, undefined);
  assert.equal(compare('half', { pool: 'runpod' }).best.id, '2xRP1');
  assert.equal(compare('hour', { pool: 'tested' }).best.id, '1xV50');
  assert.equal(compare('pace', { pool: 'runpod', cap: 1 }).best, undefined);
  assert.equal(compare('pace', { pool: 'runpod', cap: 1, pace: 545 }).best.id, '1xRP1');
  assert.equal(compare('hour', { factor: 1.2 }).best.peak, 2613);
});

test('completed goals respect GPU cap and rank by cost or elapsed time independently', () => {
  assert.equal(compare('cost').best.id, '1xVQ');
  assert.equal(compare('speed').best.id, '4xVQ');
  assert.equal(compare('speed', { cap: 16 }).best.id, '16xVQ');
  assert.equal(compare('speed', { cap: 2 }).best.id, '2xVQ');
});
