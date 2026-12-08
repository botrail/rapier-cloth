import {test,expect} from '@playwright/test';
import {validateFrame} from '../../src/live-protocol.js';

test.skip(process.env.CLOTH_LIVE_NEDO !== '1', 'Requires the compact NeDO server');
const snapshot = page => page.evaluate(() => window.__clothLive.snapshot());

test('compact NeDO applies a queued lift, releases a grasp and resets the live mesh', async ({page}, testInfo) => {
  const errors = [], responses = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('websocket', socket => socket.on('framereceived', ({payload}) => {
    const frame = JSON.parse(payload);
    if (frame.scene === 'nedo_towel') responses.push(frame);
  }));
  await page.goto('/live.html?scene=nedo_towel');
  await expect(page.locator('#mesh-info')).toContainText('NeDO Compact (192)');
  await expect(page.locator('#status')).toHaveText('Paused');
  const initial = await snapshot(page);
  const left = initial.nedo.grasps.find(g => g.gripper === 0).points[0].material.particle;
  const y = 3 * left + 1;
  expect(initial.step).toBe(0);
  expect(initial.nedo.sample.held_vertices).toBe(53);
  expect(initial.nedo.model).toBe('compact');
  await expect(page.locator('#cap-policy')).toBeHidden();

  async function command(name) {
    const id = (await snapshot(page)).requestId;
    await page.getByRole('button',{name,exact:true}).click();
    await expect.poll(async () => {
      const s = await snapshot(page);
      return s.requestId > id && !s.pending && s.queued === 0;
    }).toBe(true);
    return snapshot(page);
  }

  const queued = await command('Y +');
  expect(queued.positions).toEqual(initial.positions);
  expect(queued.nedo.desired[0].translation[1]).toBeCloseTo(initial.grippers[0].translation[1] + 0.005, 10);
  const moved = await command('Step frame');
  expect(moved.step).toBe(1);
  expect(moved.time).toBeCloseTo(0.1, 12);
  expect(moved.advancedSubsteps).toBe(8);
  expect(moved.nedo.sample.iterations).toBe(24);
  expect(moved.positions[y] - initial.positions[y]).toBeCloseTo(0.005, 8);
  expect(moved.grippers[0].translation[1]).toBeCloseTo(queued.nedo.desired[0].translation[1], 10);
  expect(moved.positions).toEqual(moved.sourcePositions.map(Math.fround));
  const wireFrame = responses.find(f => f.advanced_substeps === 8);
  expect(wireFrame.h).toBe(0.0125);
  expect(() => validateFrame({...wireFrame, advanced_substeps:1})).toThrow('accepted substeps');
  expect(() => validateFrame({...wireFrame, nedo:{...wireFrame.nedo,model:'full'}})).toThrow('NeDO model');

  const released = await command('Release left gripper');
  expect(released.positions).toEqual(moved.positions);
  expect(released.advancedSubsteps).toBe(0);
  expect(released.nedo.sample.held_vertices).toBe(26);
  expect(released.grippers.map(g => g.visible)).toEqual([true,true]);
  expect(released.nedo.grippers.map(g => g.holding)).toEqual([false,true]);
  const free = await command('Step frame');
  expect(free.positions[y]).toBeLessThan(moved.positions[y]);
  expect(free.positions).toEqual(free.sourcePositions.map(Math.fround));
  expect(free.nedo.residual_rms_N).toBeGreaterThanOrEqual(0);
  await page.screenshot({path:testInfo.outputPath('nedo-manual-release.png'),fullPage:true});
  const reset = await command('Reset');
  expect(reset.step).toBe(0);
  expect(reset.positions).toEqual(initial.positions);
  expect(reset.nedo.sample.held_vertices).toBe(53);
  await page.locator('#implicit-case').selectOption('lift_5mm');
  expect((await command('Reset')).nedo.variant).toBe('lift_5mm');
  await expect(page.locator('#error')).toBeEmpty();
  expect(errors).toEqual([]);
});
